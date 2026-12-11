"""High-throughput local multi-genome batch runner for DefenseHub (--no-structure).

Runs the exact 4-engine DefenseHub pipeline (Prep -> DF + GeneCLR + DP + ProstT5-Foldseek -> Integrate)
for large cohorts (e.g., 96-well plates) on a multi-GPU / multi-CPU server with:
  1. Parallel Pyrodigal ORF calling (CPU pool).
  2. Parallel DefenseFinder v3 (CPU pool, concurrent with GPU stages).
  3. Persistent-model GeneCLR-DF workers (1 model load per GPU across assigned strains).
  4. Multi-GPU DefensePredictor worker pool (standard defense_predictor per genome, zero modification).
  5. Globally sequence-deduplicated ProstT5 AA->3Di (4-GPU persistent workers) + single Foldseek search
     against DefenseStructDB, fanned out losslessly to every strain's exact prostt5/ output layout.
  6. Parallel DefenseHub integration (per-strain TSVs, report.md, defense_browser.html, view.sh)
     plus cohort-level summary matrices.

Every stage is idempotent and resumable via standard *.done sentinel files.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config


def _read_faa(path: Path) -> list[tuple[str, str]]:
    recs: list[tuple[str, str]] = []
    gid: str | None = None
    buf: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if gid is not None:
                    s = "".join(buf).replace("*", "").strip().upper()
                    if s:
                        recs.append((gid, s))
                gid = line[1:].strip().split()[0]
                buf = []
            elif gid is not None:
                buf.append(line.strip())
    if gid is not None:
        s = "".join(buf).replace("*", "").strip().upper()
        if s:
            recs.append((gid, s))
    return recs


# ---------------------------------------------------------------------------
# Stage 1: Parallel Prep
# ---------------------------------------------------------------------------
def _prep_one(item: dict) -> tuple[str, int, str]:
    from .prep import run_prep

    sid = item["sample_id"]
    wdir = Path(item["workdir"])
    done = wdir / "prep" / "prep.done"
    if done.is_file() and (wdir / "prep" / "proteins.faa").is_file():
        return sid, -1, "cached"
    n = run_prep(item["fasta"], wdir / "prep")
    return sid, n, "ok"


def run_batch_prep(items: list[dict], workers: int = 32) -> None:
    t0 = time.monotonic()
    done_cnt = 0
    cached_cnt = 0
    total_genes = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for sid, n, status in ex.map(_prep_one, items):
            if status == "cached":
                cached_cnt += 1
            else:
                done_cnt += 1
                total_genes += n
    print(
        f"[batch-prep] Done in {time.monotonic()-t0:.1f}s: "
        f"{done_cnt} prepped ({total_genes} ORFs), {cached_cnt} cached.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage 2a: Parallel DefenseFinder (CPU)
# ---------------------------------------------------------------------------
def _df_one(args: tuple[dict, dict, int]) -> tuple[str, str]:
    item, cfg, threads = args
    sid = item["sample_id"]
    wdir = Path(item["workdir"])
    out = wdir / "raw" / "defensefinder"
    if (out / "df.done").is_file() and (out / "df_genes.tsv").is_file():
        return sid, "cached"
    out.mkdir(parents=True, exist_ok=True)
    bindir = tempfile.mkdtemp(prefix="dfbin_")
    try:
        os.symlink(cfg["hmmsearch"], Path(bindir) / "hmmsearch")
        env = dict(os.environ, PATH=f"{bindir}:{Path(cfg['defense_finder_bin']).parent}:{os.environ['PATH']}")
        cmd = [
            cfg["defense_finder_bin"], "run", str(wdir / "prep" / "proteins.faa"),
            "--db-type", "gembase",
            "--models-dir", cfg["df_models_dir"],
            "--skip-model-version-check",
            "-w", str(threads),
            "-o", str(out),
        ]
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for kind in ("genes", "systems", "hmmer"):
            src = out / f"proteins_defense_finder_{kind}.tsv"
            if not src.exists():
                raise FileNotFoundError(src)
            shutil.copy(src, out / f"df_{kind}.tsv")
        (out / "df.done").write_text("ok\n", encoding="utf-8")
        return sid, "ok"
    finally:
        shutil.rmtree(bindir, ignore_errors=True)


def run_batch_df(items: list[dict], cfg: dict, workers: int = 24, threads_per_worker: int = 4) -> None:
    t0 = time.monotonic()
    pending = [it for it in items if not (Path(it["workdir"]) / "raw" / "defensefinder" / "df.done").is_file()]
    if not pending:
        print(f"[batch-df] All {len(items)} genomes already cached.", flush=True)
        return
    print(f"[batch-df] Running DefenseFinder on {len(pending)} genomes ({workers}x{threads_per_worker} CPUs)...", flush=True)
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_df_one, (it, cfg, threads_per_worker)) for it in pending]
        for fut in concurrent.futures.as_completed(futs):
            sid, _ = fut.result()
            ok += 1
            if ok % 25 == 0 or ok == len(pending):
                print(f"[batch-df] Progress: {ok}/{len(pending)} ({time.monotonic()-t0:.1f}s)", flush=True)
    print(f"[batch-df] Completed {ok} genomes in {time.monotonic()-t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 2b: Persistent-Model Multi-GPU GeneCLR-DF
# ---------------------------------------------------------------------------
def _geneclr_worker_cli(workdirs_file: Path, cfg_path: str | None) -> None:
    import torch
    import defense_finder
    from defense_finder.GeneCLR_DF import geneclr_helper as gch
    from defense_finder.GeneCLR_DF.geneclr.datamodule_inference import InferenceGeneFragmentCollate

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    cfg = load_config(cfg_path)
    pkg = Path(defense_finder.__file__).parent
    model_dir = Path(cfg["geneclr_models"])
    ckpt = model_dir / "classifier" / "geneCLR_weights_inference.ckpt"
    esm = model_dir / "esm2"
    config_yaml = pkg / "GeneCLR_DF" / "finetuning_config_minimal.yaml"
    thr = pd.read_json(pkg / "config.json").to_dict()

    workdirs = [Path(line.strip()) for line in workdirs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [w for w in workdirs if not (w / "raw" / "geneclr" / "geneclr.done").is_file()]
    if not todo:
        return

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    t0 = time.monotonic()
    collate = InferenceGeneFragmentCollate(esm_model_path=str(esm), tokenizer_path=str(esm), device=device, seq_len=64)
    collate._load_esm()
    model = gch.load_geneclr_classification_for_inference(str(ckpt), str(config_yaml), device=device)
    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    print(f"[geneclr-gpu{gpu_tag}] Model loaded in {time.monotonic()-t0:.1f}s; scoring {len(todo)} genomes...", flush=True)

    token_budget = 24576
    context_batch = 64

    for idx_w, wdir in enumerate(todo, start=1):
        orfs = pd.read_csv(wdir / "prep" / "orfs.tsv", sep="\t")
        starts = np.where(orfs.strand == "-", orfs.end, orfs.start).astype(np.float32)
        ends = np.where(orfs.strand == "-", orfs.start, orfs.end).astype(np.float32)
        sequences = orfs.sequence.tolist()

        uniq = list(dict.fromkeys(s[:1022] for s in sequences))
        uidx = {s: i for i, s in enumerate(uniq)}
        emb = torch.empty((len(uniq), 480), dtype=torch.float32)
        order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))
        pos = 0
        while pos < len(order):
            count = 1
            while (pos + count < len(order) and count < 128
                   and (len(uniq[order[pos + count]]) + 2) * (count + 1) <= token_budget):
                count += 1
            batch = order[pos:pos + count]
            emb[batch] = collate._embed_sequences([uniq[i] for i in batch]).cpu()
            pos += count
        embeddings = emb[[uidx[s[:1022]] for s in sequences]]

        groups = defaultdict(list)
        for i, c in enumerate(orfs.contig):
            groups[c].append(i)
        mapping = []
        for members in groups.values():
            frame = pd.DataFrame({
                "hit_id": orfs.gene_id.iloc[members].values,
                "start": starts[members],
                "end": ends[members],
                "sequence": [sequences[i] for i in members],
            })
            _, local = gch.create_overlapping_windows(frame, window_size=64, stride=32)
            mapping.extend([[members[i] if i >= 0 else -1 for i in row] for row in local])

        starts_t, ends_t = torch.tensor(starts), torch.tensor(ends)
        logits = []
        with torch.inference_mode():
            for p in range(0, len(mapping), context_batch):
                idx = torch.tensor(mapping[p:p + context_batch], dtype=torch.long)
                mask = idx >= 0
                safe = idx.clamp(min=0)
                e = embeddings[safe] * mask.unsqueeze(-1)
                s_, e_ = starts_t[safe] * mask, ends_t[safe] * mask
                dist = collate._compute_distance_tensor(s_, e_)
                out = model(e.to(device), dist.to(device), attention_mask=mask.to(device))
                if out.ndim == 3 and out.shape[-1] == 1:
                    out = out.squeeze(-1)
                logits.append(out.cpu())
        scores = np.asarray(gch.average_overlapping_scores(torch.cat(logits), mapping, len(orfs)), dtype=float)
        if scores.shape != (len(orfs),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid GeneCLR scores in {wdir}")

        res = pd.DataFrame({"hit_id": orfs.gene_id, "logit_Def": scores})
        res["above_F1_thresh"] = res.logit_Def >= thr["F1"]["GENECLRDF"]
        res["above_FDR_1p_thresh"] = res.logit_Def >= thr["FDR_99"]["GENECLRDF"]
        res["above_FDR_0.1p_thresh"] = res.logit_Def >= thr["FDR_999"]["GENECLRDF"]
        out_dir = wdir / "raw" / "geneclr"
        out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_dir / "geneclr.tsv", sep="\t", index=False, float_format="%.5f")
        (out_dir / "geneclr.done").write_text("ok\n", encoding="utf-8")
        if idx_w % 10 == 0 or idx_w == len(todo):
            print(f"[geneclr-gpu{gpu_tag}] {idx_w}/{len(todo)} ({time.monotonic()-t0:.1f}s)", flush=True)


def run_batch_geneclr(items: list[dict], cfg: dict, gpus: list[str], tmp_root: Path) -> None:
    pending = [it["workdir"] for it in items if not (Path(it["workdir"]) / "raw" / "geneclr" / "geneclr.done").is_file()]
    if not pending:
        print(f"[batch-geneclr] All {len(items)} genomes already cached.", flush=True)
        return
    t0 = time.monotonic()
    print(f"[batch-geneclr] Scoring {len(pending)} genomes across GPUs {','.join(gpus)}...", flush=True)
    shards: list[list[str]] = [[] for _ in gpus]
    for i, wd in enumerate(pending):
        shards[i % len(gpus)].append(wd)

    procs: list[subprocess.Popen] = []
    for s_idx, gid in enumerate(gpus):
        if not shards[s_idx]:
            continue
        sf = tmp_root / f"geneclr_shard_gpu{gid}.txt"
        sf.write_text("\n".join(shards[s_idx]) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        p = subprocess.Popen(
            [cfg["python_main"], "-m", "defensehub.batch_local", "--geneclr-worker", str(sf)],
            env=env,
        )
        procs.append(p)
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"GeneCLR worker failed with rc={rc}")
    print(f"[batch-geneclr] Completed {len(pending)} genomes in {time.monotonic()-t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 2c: Persistent-Model Multi-GPU DefensePredictor
# ---------------------------------------------------------------------------
def _dp_worker_cli(workdirs_file: Path) -> None:
    import warnings
    import torch
    import esm
    from defense_predictor import core as dpc

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([argparse.Namespace])

    workdirs = [Path(line.strip()) for line in workdirs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [w for w in workdirs if not (w / "raw" / "defensepredictor" / "dp.done").is_file()]
    if not todo:
        return

    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    t0 = time.monotonic()
    # Load ESM2-150M ONCE and patch dpc.get_representations to reuse it with higher batch budget!
    model_path = str(Path(dpc.__file__).parent / "esm2_t30_150M_UR50D.pt")
    esm_model, alphabet = esm.pretrained.load_model_and_alphabet(model_path)
    esm_model = esm_model.cuda().eval()
    batch_converter = alphabet.get_batch_converter(1022)
    repr_layer = 30

    # Preload 5 LightGBM folds ONCE too
    orig_load_model = dpc.load_model
    lgb_cache = {
        f"beaker_fold_{k}.pkl": orig_load_model(f"beaker_fold_{k}.pkl")
        for k in range(5)
    }

    def _fast_load_model(model_f):
        return lgb_cache.get(model_f) or orig_load_model(model_f)

    def _fast_get_representations(faa_file):
        dataset = dpc.FastaBatchedDataset.from_file(faa_file)
        batches = dataset.get_batch_indices(8192, extra_toks_per_seq=1)
        loader = torch.utils.data.DataLoader(dataset, collate_fn=batch_converter, batch_sampler=batches)
        rep_list = []
        label_list = []
        with torch.inference_mode():
            for labels, strs, toks in loader:
                toks = toks.to(device="cuda", non_blocking=True)
                out = esm_model(toks, repr_layers=[repr_layer], return_contacts=False)
                reps = out["representations"][repr_layer]
                for i, label in enumerate(labels):
                    tlen = min(1022, len(strs[i]))
                    rep_list.append(reps[i, 1 : tlen + 1].mean(0).cpu().numpy())
                    label_list.append(label.split(" ")[0])
        torch.cuda.empty_cache()
        rep_df = pd.DataFrame(rep_list, index=label_list, columns=[f"ft{i+1}" for i in range(640)])
        return rep_df

    dpc.get_representations = _fast_get_representations
    dpc.load_model = _fast_load_model
    # Silence tqdm spam inside worker
    dpc.tqdm = lambda x, *a, **kw: x
    print(f"[dp-gpu{gpu_tag}] Loaded ESM2-150M + 5 LightGBM folds in {time.monotonic()-t0:.1f}s; scoring {len(todo)} genomes...", flush=True)

    for idx_w, wdir in enumerate(todo, start=1):
        out_dir = wdir / "raw" / "defensepredictor"
        out_dir.mkdir(parents=True, exist_ok=True)
        gff_path = str(wdir / "prep" / "genome.gff")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Redirect noisy print statements from defense_predictor.core
            old_stdout = sys.stdout
            sys.stdout = open(os.devnull, "w")
            try:
                out_df, _ = dpc.defense_predictor(gff=gff_path)
            finally:
                sys.stdout.close()
                sys.stdout = old_stdout
        out_df.to_csv(out_dir / "defense_predictor.csv", index=False)
        (out_dir / "dp.done").write_text("ok\n", encoding="utf-8")
        if idx_w % 10 == 0 or idx_w == len(todo):
            print(f"[dp-gpu{gpu_tag}] {idx_w}/{len(todo)} ({time.monotonic()-t0:.1f}s)", flush=True)


def run_batch_dp(items: list[dict], cfg: dict, gpu_slots: list[str], tmp_root: Path) -> None:
    pending = [it["workdir"] for it in items if not (Path(it["workdir"]) / "raw" / "defensepredictor" / "dp.done").is_file()]
    if not pending:
        print(f"[batch-dp] All {len(items)} genomes already cached.", flush=True)
        return
    t0 = time.monotonic()
    print(f"[batch-dp] Scoring {len(pending)} genomes across {len(gpu_slots)} worker slots ({','.join(gpu_slots)})...", flush=True)
    shards: list[list[str]] = [[] for _ in gpu_slots]
    for i, wd in enumerate(pending):
        shards[i % len(gpu_slots)].append(wd)

    procs: list[subprocess.Popen] = []
    for s_idx, gid in enumerate(gpu_slots):
        if not shards[s_idx]:
            continue
        sf = tmp_root / f"dp_shard_{s_idx}_gpu{gid}.txt"
        sf.write_text("\n".join(shards[s_idx]) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        repo_root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        p = subprocess.Popen(
            [cfg["python_dp"], "-m", "defensehub.batch_local", "--dp-worker", str(sf)],
            env=env,
        )
        procs.append(p)
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"DefensePredictor worker failed with rc={rc}")
    print(f"[batch-dp] Completed {len(pending)} genomes in {time.monotonic()-t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 2d: Globally Deduplicated ProstT5 AA->3Di + Single Foldseek Search
# ---------------------------------------------------------------------------
def _prostt5_worker_cli(faa_in: Path, out_3di: Path, out_conf: Path, model_dir: Path, cnn_ckpt: Path, max_res: int) -> None:
    from .run_prostt5 import _read_protein_fasta, predict_3di_shard

    recs = _read_protein_fasta(faa_in)
    t0 = time.monotonic()
    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    print(f"[p5-gpu{gpu_tag}] Predicting 3Di for {len(recs)} unique proteins (budget={max_res})...", flush=True)
    preds = predict_3di_shard(
        recs,
        model_dir=model_dir,
        cnn_ckpt=cnn_ckpt,
        max_residues_per_batch=max_res,
    )
    with open(out_3di, "w", encoding="utf-8") as fh, open(out_conf, "w", encoding="utf-8") as cf:
        cf.write("uid\tprostt5_3di_conf\n")
        for uid, _ in recs:
            s3, conf = preds[uid]
            fh.write(f">{uid}\n{s3}\n")
            cf.write(f"{uid}\t{conf}\n")
    print(f"[p5-gpu{gpu_tag}] Finished {len(recs)} proteins in {time.monotonic()-t0:.1f}s", flush=True)


def run_batch_prostt5(items: list[dict], cfg: dict, gpus: list[str], tmp_root: Path, fs_threads: int = 64) -> None:
    pending = [it for it in items if not (Path(it["workdir"]) / "prostt5" / "prostt5.done").is_file()]
    if not pending:
        print(f"[batch-prostt5] All {len(items)} genomes already cached.", flush=True)
        return

    t0 = time.monotonic()
    # 1. Global exact AA sequence deduplication across all pending genomes
    seq_to_uid: dict[str, str] = {}
    uid_to_seq: list[tuple[str, str]] = []
    strain_records: dict[str, list[tuple[str, str]]] = {}  # sample_id -> [(gene_id, uid)]
    total_orfs = 0

    for it in pending:
        wdir = Path(it["workdir"])
        recs = _read_faa(wdir / "prep" / "proteins.faa")
        total_orfs += len(recs)
        s_map: list[tuple[str, str]] = []
        for gid, seq in recs:
            uid = seq_to_uid.get(seq)
            if uid is None:
                uid = f"U{len(uid_to_seq):07d}"
                seq_to_uid[seq] = uid
                uid_to_seq.append((uid, seq))
            s_map.append((gid, uid))
        strain_records[it["sample_id"]] = s_map

    dedup_pct = 100.0 * (1.0 - len(uid_to_seq) / max(total_orfs, 1))
    print(
        f"[batch-prostt5] {len(pending)} genomes: {total_orfs:,} total ORFs -> "
        f"{len(uid_to_seq):,} unique sequences ({dedup_pct:.1f}% dedup savings)!",
        flush=True,
    )

    p5_dir = tmp_root / "prostt5_global"
    p5_dir.mkdir(parents=True, exist_ok=True)
    all_aa = p5_dir / "uniq_aa.faa"
    all_3di = p5_dir / "uniq_3di.faa"
    all_conf = p5_dir / "uniq_conf.tsv"
    raw_hits = p5_dir / "foldseek_uniq_raw.tsv"

    # 2. 4-GPU length-balanced ProstT5 3Di prediction (resumable if uniq_3di.faa complete)
    if not (all_3di.is_file() and all_conf.is_file() and (p5_dir / "3di.done").is_file()):
        sorted_uids = sorted(uid_to_seq, key=lambda r: len(r[1]), reverse=True)
        n_g = len(gpus)
        shards: list[list[tuple[str, str]]] = [[] for _ in range(n_g)]
        for i, rec in enumerate(sorted_uids):
            shards[i % n_g].append(rec)

        procs: list[tuple[subprocess.Popen, Path, Path]] = []
        for s_idx, gid in enumerate(gpus):
            if not shards[s_idx]:
                continue
            in_f = p5_dir / f"s{s_idx}.faa"
            o3 = p5_dir / f"s{s_idx}_3di.faa"
            oc = p5_dir / f"s{s_idx}_conf.tsv"
            with open(in_f, "w", encoding="utf-8") as fh:
                for uid, seq in shards[s_idx]:
                    fh.write(f">{uid}\n{seq}\n")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            max_res = "12000" if str(gid) == "0" else "16000"
            p = subprocess.Popen(
                [
                    cfg["python_main"], "-m", "defensehub.batch_local",
                    "--p5-worker-in", str(in_f),
                    "--p5-worker-3di", str(o3),
                    "--p5-worker-conf", str(oc),
                    "--p5-max-res", max_res,
                ],
                env=env,
            )
            procs.append((p, o3, oc))

        s3di_by_uid: dict[str, str] = {}
        conf_by_uid: dict[str, float] = {}
        for p, o3, oc in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"ProstT5 worker failed with rc={rc}")
            for uid, s3 in _read_faa(o3):
                s3di_by_uid[uid] = s3
            cdf = pd.read_csv(oc, sep="\t")
            for _, r in cdf.iterrows():
                conf_by_uid[str(r["uid"])] = float(r["prostt5_3di_conf"])

        with open(all_aa, "w", encoding="utf-8") as fa, \
             open(all_3di, "w", encoding="utf-8") as f3, \
             open(all_conf, "w", encoding="utf-8") as fc:
            fc.write("uid\tprostt5_3di_conf\n")
            for uid, seq in uid_to_seq:
                fa.write(f">{uid}\n{seq}\n")
                f3.write(f">{uid}\n{s3di_by_uid[uid]}\n")
                fc.write(f"{uid}\t{conf_by_uid[uid]}\n")
        (p5_dir / "3di.done").write_text("ok\n", encoding="utf-8")
        print(f"[batch-prostt5] Global 3Di complete in {time.monotonic()-t0:.1f}s.", flush=True)
    else:
        cdf = pd.read_csv(all_conf, sep="\t")
        conf_by_uid = {str(r["uid"]): float(r["prostt5_3di_conf"]) for _, r in cdf.iterrows()}
        print(f"[batch-prostt5] Reusing cached global 3Di ({len(conf_by_uid):,} unique seqs).", flush=True)

    # 3. Single Foldseek 3Di+AA search vs DefenseStructDB
    fs_cols = ["query", "target", "fident", "alnlen", "evalue", "bits", "qcov", "tcov"]
    db_prefix = Path(cfg["defense_foldseek_db"])
    meta_tsv = db_prefix.parent / "metadata.tsv"
    p5_evalue = str(cfg.get("prostt5_evalue", "1e-3"))
    p5_sens = str(cfg.get("prostt5_sensitivity", "7.5"))

    if not (raw_hits.is_file() and (p5_dir / "fs.done").is_file()):
        t_fs = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="dh_p5_fs_", dir=str(p5_dir)) as td:
            tp = Path(td)
            qdb = tp / "qdb"
            res_db = tp / "res_db"
            stmp = tp / "tmp"
            subprocess.run([cfg["mmseqs_bin"], "createdb", str(all_aa), str(qdb), "--shuffle", "0", "-v", "1"], check=True)
            subprocess.run([cfg["mmseqs_bin"], "createdb", str(all_3di), f"{qdb}_ss", "--shuffle", "0", "-v", "1"], check=True)
            for extra in tp.glob("qdb_ss_h*"):
                extra.unlink()
            subprocess.run(
                [
                    cfg["foldseek_bin"], "search", str(qdb), str(db_prefix), str(res_db), str(stmp),
                    "--alignment-type", "2",
                    "-s", p5_sens,
                    "-e", p5_evalue,
                    "--threads", str(fs_threads),
                    "-v", "1",
                ],
                check=True,
            )
            subprocess.run(
                [
                    cfg["foldseek_bin"], "convertalis", str(qdb), str(db_prefix), str(res_db), str(raw_hits),
                    "--format-output", ",".join(fs_cols),
                    "--threads", str(fs_threads),
                    "-v", "1",
                ],
                check=True,
            )
        (p5_dir / "fs.done").write_text("ok\n", encoding="utf-8")
        print(f"[batch-prostt5] Global Foldseek search finished in {time.monotonic()-t_fs:.1f}s.", flush=True)

    # 4. Map best hit per unique sequence and fan out per-strain prostt5_defense.tsv
    meta_by_target: dict[str, dict] = {}
    if meta_tsv.is_file():
        mdf = pd.read_csv(meta_tsv, sep="\t", dtype=str).fillna("")
        for r in mdf.to_dict(orient="records"):
            meta_by_target[r["target_id"]] = r
            if r.get("filename"):
                meta_by_target[Path(r["filename"]).stem] = r
                meta_by_target[r["filename"]] = r

    best_by_uid: dict[str, dict] = {}
    if raw_hits.is_file() and raw_hits.stat().st_size > 0:
        hdf = pd.read_csv(raw_hits, sep="\t", names=fs_cols)
        hdf["evalue"] = pd.to_numeric(hdf["evalue"], errors="coerce")
        hdf["bits"] = pd.to_numeric(hdf["bits"], errors="coerce")
        hdf["fident"] = pd.to_numeric(hdf["fident"], errors="coerce")
        hdf["qcov"] = pd.to_numeric(hdf["qcov"], errors="coerce")
        hdf["tcov"] = pd.to_numeric(hdf["tcov"], errors="coerce")
        hdf = hdf.sort_values(by=["evalue", "bits"], ascending=[True, False], kind="mergesort")
        hdf = hdf.drop_duplicates(subset=["query"], keep="first")
        for r in hdf.to_dict(orient="records"):
            uid = str(r["query"])
            raw_t = str(r["target"])
            t_key = raw_t.replace(".pdb", "").replace(".cif", "")
            t_meta = meta_by_target.get(raw_t) or meta_by_target.get(t_key) or (
                meta_by_target.get(t_key.rsplit("_", 1)[0]) if "_" in t_key else None
            ) or {}
            best_by_uid[uid] = {
                "p5_target": raw_t,
                "p5_activity": t_meta.get("activity") or "Defense",
                "p5_defense_system": t_meta.get("system", t_key),
                "p5_defense_subsystem": t_meta.get("subsystem", ""),
                "p5_defense_gene": t_meta.get("gene_name", t_key),
                "p5_fident": float(r["fident"]) if pd.notna(r["fident"]) else np.nan,
                "p5_alnlen": int(r["alnlen"]) if pd.notna(r["alnlen"]) else np.nan,
                "p5_evalue": float(r["evalue"]) if pd.notna(r["evalue"]) else np.nan,
                "p5_bits": float(r["bits"]) if pd.notna(r["bits"]) else np.nan,
                "p5_qcov": float(r["qcov"]) if pd.notna(r["qcov"]) else np.nan,
                "p5_tcov": float(r["tcov"]) if pd.notna(r["tcov"]) else np.nan,
            }

    print(f"[batch-prostt5] Unique hits: {len(best_by_uid):,}/{len(uid_to_seq):,}. Fanning out to {len(pending)} strains...", flush=True)
    for it in pending:
        wdir = Path(it["workdir"])
        out_dir = wdir / "prostt5"
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        conf_lines = ["gene_id\tprostt5_3di_conf\n"]
        for gid, uid in strain_records[it["sample_id"]]:
            cf = conf_by_uid.get(uid, np.nan)
            conf_lines.append(f"{gid}\t{cf}\n")
            h = best_by_uid.get(uid, {})
            rows.append({
                "gene_id": gid,
                "prostt5_3di_conf": cf,
                "p5_target": h.get("p5_target", ""),
                "p5_activity": h.get("p5_activity", ""),
                "p5_defense_system": h.get("p5_defense_system", ""),
                "p5_defense_subsystem": h.get("p5_defense_subsystem", ""),
                "p5_defense_gene": h.get("p5_defense_gene", ""),
                "p5_fident": h.get("p5_fident", np.nan),
                "p5_alnlen": h.get("p5_alnlen", np.nan),
                "p5_evalue": h.get("p5_evalue", np.nan),
                "p5_bits": h.get("p5_bits", np.nan),
                "p5_qcov": h.get("p5_qcov", np.nan),
                "p5_tcov": h.get("p5_tcov", np.nan),
            })
        (out_dir / "prostt5_conf.tsv").write_text("".join(conf_lines), encoding="utf-8")
        pd.DataFrame(rows).to_csv(out_dir / "prostt5_defense.tsv", sep="\t", index=False)
        (out_dir / "prostt5.done").write_text("ok\n", encoding="utf-8")

    print(f"[batch-prostt5] All {len(pending)} strains completed in {time.monotonic()-t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Parallel Integration + Cohort Atlas Aggregation
# ---------------------------------------------------------------------------
def _integrate_one(args: tuple[dict, dict]) -> tuple[str, dict]:
    from .integrate import run_integrate

    item, cfg = args
    sid = item["sample_id"]
    wdir = Path(item["workdir"])
    summary = run_integrate(wdir, cfg, sample=sid)
    return sid, summary


def run_batch_integrate(items: list[dict], cfg: dict, workers: int = 32) -> dict[str, dict]:
    t0 = time.monotonic()
    summaries: dict[str, dict] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for sid, sm in ex.map(_integrate_one, [(it, cfg) for it in items]):
            summaries[sid] = sm
    print(f"[batch-integrate] Integrated {len(summaries)} strains in {time.monotonic()-t0:.1f}s.", flush=True)
    return summaries


def build_cohort_atlas(items: list[dict], out_root: Path, prefix: str = "cohort") -> None:
    strain_rows: list[dict] = []
    all_sys_frames: list[pd.DataFrame] = []
    p5_rescue_frames: list[pd.DataFrame] = []
    tier2_frames: list[pd.DataFrame] = []
    sys_counts_by_strain: dict[str, dict[str, int]] = {}

    for it in items:
        sid = it["sample_id"]
        wdir = Path(it["workdir"])
        sm = json.loads((wdir / "integrated" / "summary.json").read_text(encoding="utf-8"))
        sys_df = pd.read_csv(wdir / "integrated" / "defense_systems_integrated.tsv", sep="\t", dtype=str).fillna("")
        cand_df = pd.read_csv(wdir / "integrated" / "defense_genes_all_candidates.tsv", sep="\t", dtype=str).fillna("")

        tc = sm.get("tier_counts", {})
        p5_only_df = cand_df[cand_df["tools_supporting"] == "ProstT5-Foldseek"].copy() if len(cand_df) else pd.DataFrame()
        p5_only_genes = len(p5_only_df)
        p5_only_loci = int((sys_df["supporting_tools"] == "ProstT5-Foldseek").sum()) if len(sys_df) else 0
        df_sys_cnt = int((sys_df["source"] == "DefenseFinder").sum()) if len(sys_df) else 0
        tier2_loci_cnt = int(((sys_df["source"] == "Integrated_Novel") & (sys_df["tier"] == "Tier2_HighConf_Novel")).sum()) if len(sys_df) else 0
        novel_loci_cnt = int((sys_df["source"] == "Integrated_Novel").sum()) if len(sys_df) else 0

        # System type counts for matrix (DefenseFinder named systems)
        counts: dict[str, int] = defaultdict(int)
        for _, r in sys_df.iterrows():
            stype = r.get("type", "") or "Unknown"
            if stype != "Unknown":
                counts[stype] += 1
        sys_counts_by_strain[sid] = dict(counts)

        if len(sys_df):
            sys_df.insert(0, "sample_id", sid)
            sys_df.insert(1, "plate", it.get("plate", ""))
            sys_df.insert(2, "well", it.get("well", ""))
            sys_df.insert(3, "species", it.get("species", ""))
            sys_df.insert(4, "genus", it.get("genus", ""))
            all_sys_frames.append(sys_df)
            t2 = sys_df[(sys_df["source"] == "Integrated_Novel") & (sys_df["tier"] == "Tier2_HighConf_Novel")]
            if len(t2):
                tier2_frames.append(t2)

        if len(p5_only_df):
            keep_cols = [c for c in (
                "gene_id", "contig", "start", "end", "strand", "aa_len",
                "p5_activity", "p5_defense_system", "p5_defense_subsystem", "p5_defense_gene",
                "p5_evalue", "p5_bits", "p5_fident", "p5_qcov", "p5_tcov", "prostt5_3di_conf",
                "geneclr_logit", "dp_mean_log_odds", "locus_id",
            ) if c in p5_only_df.columns]
            sub = p5_only_df[keep_cols].copy()
            sub.insert(0, "sample_id", sid)
            sub.insert(1, "plate", it.get("plate", ""))
            sub.insert(2, "well", it.get("well", ""))
            sub.insert(3, "species", it.get("species", ""))
            sub.insert(4, "genus", it.get("genus", ""))
            p5_rescue_frames.append(sub)

        strain_rows.append({
            "sample_id": sid,
            "plate": it.get("plate", ""),
            "well": it.get("well", ""),
            "strain_id": it.get("strain_id", ""),
            "species": it.get("species", ""),
            "genus": it.get("genus", ""),
            "family": it.get("family", ""),
            "total_orfs": sm.get("total_orfs", 0),
            "total_candidates": sm.get("total_candidates", len(cand_df)),
            "df_systems": df_sys_cnt,
            "tier2_novel_loci": tier2_loci_cnt,
            "prostt5_only_loci": p5_only_loci,
            "prostt5_only_genes": p5_only_genes,
            "all_novel_loci": novel_loci_cnt,
            "tier1_known_genes": tc.get("Tier1_Known_System", 0),
            "tier2_highconf_novel_genes": tc.get("Tier2_HighConf_Novel", 0),
            "tier3_medconf_novel_genes": tc.get("Tier3_MediumConf_Novel", 0),
            "tier4_sensitive_genes": tc.get("Tier4_Sensitive_Candidate", 0),
            "df_system_types": ";".join(sorted(counts.keys())),
            "browser_html": str(wdir / "integrated" / "defense_browser.html"),
            "view_sh": str(wdir / "view.sh"),
        })

    strain_df = pd.DataFrame(strain_rows)
    strain_df.to_csv(out_root / f"{prefix}_strain_summary.tsv", sep="\t", index=False)

    all_sys = pd.concat(all_sys_frames, ignore_index=True) if all_sys_frames else pd.DataFrame()
    all_sys.to_csv(out_root / f"{prefix}_all_systems.tsv", sep="\t", index=False)

    t2_all = pd.concat(tier2_frames, ignore_index=True) if tier2_frames else pd.DataFrame()
    t2_all.to_csv(out_root / f"{prefix}_tier2_novel_loci.tsv", sep="\t", index=False)

    p5_all = pd.concat(p5_rescue_frames, ignore_index=True) if p5_rescue_frames else pd.DataFrame()
    p5_all.to_csv(out_root / f"{prefix}_prostt5_rescues.tsv", sep="\t", index=False)

    # Presence/count matrix: strains x named DefenseFinder system types (ordered by prevalence)
    sys_totals: dict[str, int] = defaultdict(int)
    for counts in sys_counts_by_strain.values():
        for k, v in counts.items():
            sys_totals[k] += (1 if v > 0 else 0)
    ordered_types = [k for k, _ in sorted(sys_totals.items(), key=lambda kv: (-kv[1], kv[0]))]
    mat_rows = []
    for it in items:
        sid = it["sample_id"]
        c = sys_counts_by_strain[sid]
        row = {
            "sample_id": sid,
            "plate": it.get("plate", ""),
            "well": it.get("well", ""),
            "species": it.get("species", ""),
            "genus": it.get("genus", ""),
        }
        for st in ordered_types:
            row[st] = c.get(st, 0)
        mat_rows.append(row)
    pd.DataFrame(mat_rows).to_csv(out_root / f"{prefix}_system_matrix.tsv", sep="\t", index=False)

    print(
        f"[batch-atlas] Wrote {prefix}_strain_summary.tsv ({len(strain_df)} strains), "
        f"{prefix}_all_systems.tsv ({len(all_sys)} loci), "
        f"{prefix}_tier2_novel_loci.tsv ({len(t2_all)} Tier2 high-conf novel loci), "
        f"{prefix}_prostt5_rescues.tsv ({len(p5_all)} ProstT5-only rescued genes), "
        f"{prefix}_system_matrix.tsv ({len(ordered_types)} DF system types).",
        flush=True,
    )
    write_cohort_portal(out_root, strain_df, ordered_types, prefix=prefix)


def write_cohort_portal(
    out_root: Path,
    strain_df: pd.DataFrame,
    ordered_types: list[str],
    *,
    prefix: str = "cohort",
) -> Path:
    """Generate a minimalist pure-white cohort index.html + one-click top-level view.sh."""
    records = []
    for _, r in strain_df.iterrows():
        sid = str(r["sample_id"])
        records.append({
            "sid": sid,
            "plate": str(r.get("plate", "")),
            "well": str(r.get("well", "")),
            "species": str(r.get("species", "")),
            "genus": str(r.get("genus", "")),
            "orfs": int(r.get("total_orfs", 0)),
            "cand": int(r.get("total_candidates", 0)),
            "df": int(r.get("df_systems", 0)),
            "t2": int(r.get("tier2_novel_loci", 0)),
            "p5": int(r.get("prostt5_only_genes", 0)),
            "sys": [x for x in str(r.get("df_system_types", "")).split(";") if x],
            "href": f"strains/{sid}/integrated/defense_browser.html",
        })

    plates = sorted({x["plate"] for x in records if x["plate"]})
    genera = sorted({x["genus"] for x in records if x["genus"]})
    total_orfs = sum(x["orfs"] for x in records)
    total_df = sum(x["df"] for x in records)
    total_t2 = sum(x["t2"] for x in records)
    total_p5 = sum(x["p5"] for x in records)

    payload = json.dumps(
        {
            "title": f"DefenseHub Cohort Atlas — {prefix}",
            "n_strains": len(records),
            "total_orfs": total_orfs,
            "total_df": total_df,
            "total_t2": total_t2,
            "total_p5": total_p5,
            "plates": plates,
            "genera": genera,
            "systems": ordered_types,
            "rows": records,
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DefenseHub Cohort Atlas — {prefix}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: #ffffff; color: #111827;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px; line-height: 1.45;
  }}
  header {{
    position: sticky; top: 0; z-index: 20; background: #ffffff;
    border-bottom: 1px solid #e5e7eb; padding: 14px 24px;
  }}
  .top-row {{ display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 12px; }}
  h1 {{ margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.01em; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill {{
    border: 1px solid #e5e7eb; border-radius: 999px; padding: 3px 10px;
    font-size: 12px; color: #374151; background: #ffffff;
  }}
  .pill strong {{ color: #111827; font-weight: 600; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center;
  }}
  input, select {{
    height: 32px; padding: 0 10px; border: 1px solid #d1d5db; border-radius: 6px;
    background: #ffffff; color: #111827; font-size: 13px; outline: none;
  }}
  input:focus, select:focus {{ border-color: #111827; }}
  #q {{ width: 300px; max-width: 100%; }}
  .count-note {{ margin-left: auto; color: #6b7280; font-size: 12px; }}
  main {{ padding: 0 24px 36px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
  thead th {{
    position: sticky; top: 104px; background: #ffffff; z-index: 10;
    text-align: left; font-weight: 600; color: #374151; font-size: 12px;
    padding: 9px 8px; border-bottom: 1px solid #d1d5db; cursor: pointer; user-select: none;
    white-space: nowrap;
  }}
  thead th:hover {{ color: #000000; }}
  thead th.num, tbody td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tbody tr {{ border-bottom: 1px solid #f3f4f6; }}
  tbody tr:hover {{ background: #f9fafb; }}
  tbody td {{ padding: 8px; vertical-align: middle; }}
  .well {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #374151; white-space: nowrap; }}
  .sp {{ font-weight: 500; color: #111827; }}
  .sid {{ font-size: 11px; color: #6b7280; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: 4px; max-width: 560px; }}
  .tag {{
    display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px;
    border: 1px solid #e5e7eb; color: #374151; background: #ffffff; cursor: pointer;
  }}
  .tag:hover {{ border-color: #111827; color: #111827; }}
  .btn {{
    display: inline-block; padding: 5px 11px; border-radius: 6px; font-size: 12px; font-weight: 500;
    border: 1px solid #111827; color: #111827; background: #ffffff; text-decoration: none; white-space: nowrap;
  }}
  .btn:hover {{ background: #111827; color: #ffffff; }}
  .badge-p5 {{ color: #0f766e; font-weight: 600; }}
  .badge-t2 {{ color: #b45309; font-weight: 600; }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <h1 id="title">DefenseHub Cohort Atlas</h1>
    <div class="stats" id="stats"></div>
  </div>
  <div class="controls">
    <input id="q" type="search" placeholder="Search species, plate/well, sample ID, or defense system...">
    <select id="plate"><option value="">All Plates</option></select>
    <select id="genus"><option value="">All Genera</option></select>
    <select id="sys"><option value="">All Defense Systems</option></select>
    <button id="reset" style="height:32px;padding:0 10px;border:1px solid #d1d5db;border-radius:6px;background:#fff;cursor:pointer;font-size:12px;">Reset</button>
    <span class="count-note" id="shown"></span>
  </div>
</header>
<main>
  <table>
    <thead>
      <tr>
        <th data-k="well">Plate / Well</th>
        <th data-k="species">Species</th>
        <th data-k="orfs" class="num">ORFs</th>
        <th data-k="df" class="num">DF Systems</th>
        <th data-k="t2" class="num">Tier2 Novel</th>
        <th data-k="p5" class="num">ProstT5 Rescue</th>
        <th>DefenseFinder Systems</th>
        <th>Track Browser</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>
</main>
<script>
const DATA = {payload};
document.getElementById('title').textContent = DATA.title;
document.getElementById('stats').innerHTML = [
  ['Strains', DATA.n_strains.toLocaleString()],
  ['Total ORFs', DATA.total_orfs.toLocaleString()],
  ['DF Systems', DATA.total_df.toLocaleString()],
  ['Tier2 Novel Loci', DATA.total_t2.toLocaleString()],
  ['ProstT5 Rescues', DATA.total_p5.toLocaleString()],
].map(([k,v]) => `<span class="pill">${{k}}: <strong>${{v}}</strong></span>`).join('');

const plateSel = document.getElementById('plate');
DATA.plates.forEach(p => plateSel.add(new Option(p, p)));
const genusSel = document.getElementById('genus');
DATA.genera.forEach(g => genusSel.add(new Option(g, g)));
const sysSel = document.getElementById('sys');
DATA.systems.forEach(s => sysSel.add(new Option(s, s)));

let sortKey = 'well', sortAsc = true;
const qEl = document.getElementById('q');

function render() {{
  const q = qEl.value.trim().toLowerCase();
  const pl = plateSel.value;
  const gn = genusSel.value;
  const sy = sysSel.value;
  let rows = DATA.rows.filter(r => {{
    if (pl && r.plate !== pl) return false;
    if (gn && r.genus !== gn) return false;
    if (sy && !r.sys.includes(sy)) return false;
    if (q) {{
      const hay = `${{r.plate}} ${{r.well}} ${{r.sid}} ${{r.species}} ${{r.genus}} ${{r.sys.join(' ')}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  rows.sort((a, b) => {{
    let va = sortKey === 'well' ? `${{a.plate}}_${{a.well}}` : a[sortKey];
    let vb = sortKey === 'well' ? `${{b.plate}}_${{b.well}}` : b[sortKey];
    if (typeof va === 'number') return sortAsc ? va - vb : vb - va;
    return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  }});

  document.getElementById('shown').textContent = `Showing ${{rows.length}} / ${{DATA.n_strains}} strains`;
  const tb = document.getElementById('tbody');
  tb.innerHTML = rows.map(r => `
    <tr>
      <td class="well">${{r.plate}} ${{r.well}}</td>
      <td><div class="sp">${{r.species}}</div><div class="sid">${{r.sid}}</div></td>
      <td class="num">${{r.orfs.toLocaleString()}}</td>
      <td class="num"><strong>${{r.df}}</strong></td>
      <td class="num"><span class="badge-t2">${{r.t2}}</span></td>
      <td class="num"><span class="badge-p5">${{r.p5}}</span></td>
      <td><div class="tags">${{r.sys.map(s => `<span class="tag" data-sys="${{s}}">${{s}}</span>`).join('')}}</div></td>
      <td><a class="btn" href="${{r.href}}" target="_blank" rel="noopener">Open Track &rarr;</a></td>
    </tr>
  `).join('');
}}

document.querySelectorAll('thead th[data-k]').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.k;
    if (sortKey === k) sortAsc = !sortAsc; else {{ sortKey = k; sortAsc = (k === 'well' || k === 'species'); }}
    render();
  }});
}});
document.getElementById('tbody').addEventListener('click', e => {{
  if (e.target.classList.contains('tag')) {{
    sysSel.value = e.target.dataset.sys;
    render();
  }}
}});
[qEl, plateSel, genusSel, sysSel].forEach(el => el.addEventListener('input', render));
[plateSel, genusSel, sysSel].forEach(el => el.addEventListener('change', render));
document.getElementById('reset').addEventListener('click', () => {{
  qEl.value = ''; plateSel.value = ''; genusSel.value = ''; sysSel.value = '';
  sortKey = 'well'; sortAsc = true; render();
}});
render();
</script>
</body>
</html>
"""
    index_path = out_root / "index.html"
    index_path.write_text(html, encoding="utf-8")

    # Top-level one-click view.sh serving the entire cohort directory (index.html + all strain browsers)
    py_exe = sys.executable or "python3"
    view_sh = out_root / "view.sh"
    view_sh.write_text(
        f"""#!/usr/bin/env bash
# One-click DefenseHub Cohort Browser launcher ({prefix})
# Usage: ./view.sh [PORT]
set -euo pipefail
PORT="${{1:-8766}}"
DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PY_BIN="${{DEFENSEHUB_PYTHON:-{py_exe}}}"
command -v "$PY_BIN" >/dev/null 2>&1 || PY_BIN="python3"
echo "DefenseHub Cohort Portal ({prefix})"
echo "  URL: http://127.0.0.1:${{PORT}}/"
echo "  Dir: ${{DIR}}"
echo "  (Press Ctrl+C to stop)"
exec "$PY_BIN" - "$DIR" "$PORT" <<'PY'
import functools, http.server, socketserver, sys

root_dir, port = sys.argv[1], int(sys.argv[2])

class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

handler = functools.partial(NoCacheHandler, directory=root_dir)
socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("0.0.0.0", port), handler) as httpd:
    httpd.serve_forever()
PY
""",
        encoding="utf-8",
    )
    view_sh.chmod(0o755)
    print(f"[batch-atlas] Wrote unified cohort portal: {index_path} & launcher {view_sh}", flush=True)
    return view_sh


def run_batch(
    manifest_tsv: Path,
    out_root: Path,
    *,
    gpus: list[str] | None = None,
    prefix: str = "cohort",
    cfg_path: str | None = None,
) -> None:
    cfg = load_config(cfg_path)
    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root / "_batch_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    mdf = pd.read_csv(manifest_tsv, sep="\t", dtype=str).fillna("")
    items: list[dict] = []
    for r in mdf.to_dict(orient="records"):
        sid = r["sample_id"]
        wdir = out_root / "strains" / sid
        wdir.mkdir(parents=True, exist_ok=True)
        r["workdir"] = str(wdir)
        items.append(r)

    gpu_list = gpus or ["0", "1", "2", "3"]
    # Polite DP worker slots: 1 on GPU 0 (shared), 2 each on free GPUs 1,2,3
    dp_slots: list[str] = []
    for g in gpu_list:
        dp_slots.append(g)
        if str(g) != "0":
            dp_slots.append(g)

    t_all = time.monotonic()
    print(f"[batch] Starting DefenseHub 4-engine (--no-structure) on {len(items)} genomes -> {out_root}", flush=True)

    # Stage 1: Prep (CPU)
    run_batch_prep(items, workers=32)

    # Stage 2: Overlap CPU DefenseFinder with GPU GeneCLR -> DP -> ProstT5!
    def _gpu_pipeline() -> None:
        run_batch_geneclr(items, cfg, gpus=gpu_list, tmp_root=tmp_root)
        run_batch_dp(items, cfg, gpu_slots=dp_slots, tmp_root=tmp_root)
        run_batch_prostt5(items, cfg, gpus=gpu_list, tmp_root=tmp_root, fs_threads=64)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_df = ex.submit(run_batch_df, items, cfg, 24, 4)
        f_gpu = ex.submit(_gpu_pipeline)
        f_df.result()
        f_gpu.result()

    # Stage 3: Integrate all strains (CPU)
    run_batch_integrate(items, cfg, workers=32)

    # Stage 4: Build cohort-wide Defense Atlas
    build_cohort_atlas(items, out_root, prefix=prefix)
    print(f"[batch] ALL {len(items)} GENOMES COMPLETE in {(time.monotonic()-t_all)/60:.1f} min!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="DefenseHub local multi-genome batch runner (--no-structure)")
    ap.add_argument("--manifest", help="TSV with sample_id, fasta, and optional plate/well/species/genus/family/strain_id")
    ap.add_argument("--out-root", help="Output directory")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--prefix", default="cohort")
    ap.add_argument("--config", default=None)
    # Internal worker entrypoints
    ap.add_argument("--geneclr-worker", default=None)
    ap.add_argument("--dp-worker", default=None)
    ap.add_argument("--p5-worker-in", default=None)
    ap.add_argument("--p5-worker-3di", default=None)
    ap.add_argument("--p5-worker-conf", default=None)
    ap.add_argument("--p5-max-res", type=int, default=16000)
    args = ap.parse_args()

    if args.geneclr_worker:
        _geneclr_worker_cli(Path(args.geneclr_worker), args.config)
        return
    if args.dp_worker:
        _dp_worker_cli(Path(args.dp_worker))
        return
    if args.p5_worker_in:
        cfg = load_config(args.config)
        _prostt5_worker_cli(
            Path(args.p5_worker_in),
            Path(args.p5_worker_3di),
            Path(args.p5_worker_conf),
            Path(cfg["prostt5_model_dir"]),
            Path(cfg["prostt5_cnn_ckpt"]),
            args.p5_max_res,
        )
        return

    if not args.manifest or not args.out_root:
        ap.error("--manifest and --out-root are required")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_batch(Path(args.manifest), Path(args.out_root), gpus=gpus, prefix=args.prefix, cfg_path=args.config)


if __name__ == "__main__":
    main()
