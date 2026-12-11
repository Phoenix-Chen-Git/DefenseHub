"""Stage 4: Structure-based defense classification (MMseqs2-GPU MSA -> ESMFold2 -> Foldseek vs Defense DB)."""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _read_protein_fasta(path: Path) -> list[tuple[str, str]]:
    """Read (gene_id, clean_aa_sequence) pairs from a protein FASTA file."""
    records: list[tuple[str, str]] = []
    if not path.is_file():
        return records
    gid: str | None = None
    chunks: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if gid is not None:
                seq = re.sub(r"[^A-Z]", "", "".join(chunks).upper())
                if seq:
                    records.append((gid, seq))
            gid = line[1:].split()[0]
            chunks = []
        elif gid is not None:
            chunks.append(line)
    if gid is not None:
        seq = re.sub(r"[^A-Z]", "", "".join(chunks).upper())
        if seq:
            records.append((gid, seq))
    return records


def _parse_a3m_entries(text: str) -> list[tuple[str, str]]:
    """Parse (header, aligned_seq) records from an A3M text, stripping NUL bytes."""
    clean = text.replace("\x00", "")
    entries: list[tuple[str, str]] = []
    hdr: str | None = None
    chunks: list[str] = []
    for raw in clean.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if hdr is not None:
                entries.append((hdr, "".join(chunks)))
            hdr = line[1:].strip()
            chunks = []
        elif hdr is not None:
            chunks.append(line)
    if hdr is not None:
        entries.append((hdr, "".join(chunks)))
    return entries


def _strip_insertions(a3m_seq: str) -> str:
    """Remove lowercase A3M insertion characters, keeping match states and '-'."""
    return "".join(ch for ch in a3m_seq if not ch.islower())


def _safe_filename(gene_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", gene_id)


def _parse_gpu_list(cfg: dict, gpus_override: str | None = None) -> list[str]:
    raw = gpus_override or os.environ.get("DEFENSEHUB_GPUS") or cfg.get("local_gpus") or ""
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    items = [x.strip() for x in str(raw).split(",") if x.strip()]
    return items if items else ["0"]


def _select_fold_targets(
    workdir: Path,
    cfg: dict,
    records: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], set[str]]:
    """Decide which candidate proteins enter Stage 4 MSA + full ESMFold2 folding.

    In `fold_mode="smart"` (default):
      - Fold ONLY candidates found by DefenseFinder / GeneCLR / DefensePredictor that ProstT5 missed
        (i.e. NOT ProstT5-only rescues, and NOT already cleanly matched by ProstT5 at E<=smart_p5_evalue & cov>=smart_p5_cov).
      - All skipped ProstT5-confirmed genes receive `fold_status="prostt5_3di"` and use ProstT5-Foldseek annotations.
      - Selected genes run FULL, UNCOMPROMISED 4-DB MSA + ESMFold2 (3 loops, 50 sampling steps).
    In `fold_mode="full"` (or if ProstT5 was not run):
      - Fold ALL candidate proteins.
    """
    fold_mode = str(os.environ.get("DEFENSEHUB_FOLD_MODE") or cfg.get("fold_mode", "smart")).strip().lower()
    if fold_mode == "full":
        return list(records), set()

    cand_tsv = workdir / "integrated" / "defense_genes_all_candidates.tsv"
    if not cand_tsv.is_file():
        return list(records), set()

    cdf = pd.read_csv(cand_tsv, sep="\t", dtype={"gene_id": str})
    if "p5_evalue" not in cdf.columns:
        return list(records), set()
    p5_ev = pd.to_numeric(cdf["p5_evalue"], errors="coerce")
    if p5_ev.isna().all():
        return list(records), set()

    ev_thr = float(cfg.get("smart_p5_evalue", 1e-5))
    cov_thr = float(cfg.get("smart_p5_cov", 0.0))
    p5_qcov = pd.to_numeric(cdf.get("p5_qcov", pd.Series(1.0, index=cdf.index)), errors="coerce").fillna(1.0)
    p5_tcov = pd.to_numeric(cdf.get("p5_tcov", pd.Series(1.0, index=cdf.index)), errors="coerce").fillna(1.0)
    p5_rescue = cdf.get("p5_rescue", pd.Series(False, index=cdf.index)).astype(str).str.lower().isin(["true", "1"])

    p5_hit = p5_ev.notna() & (p5_ev <= ev_thr)
    if cov_thr > 0:
        p5_hit = p5_hit & (p5_qcov >= cov_thr) & (p5_tcov >= cov_thr)
    handled_mask = p5_rescue | p5_hit
    prostt5_handled = set(cdf.loc[handled_mask, "gene_id"].astype(str))

    to_fold = [(gid, seq) for gid, seq in records if gid not in prostt5_handled]
    return to_fold, prostt5_handled


def run_msa(workdir: Path, cfg: dict, gpus: list[str] | None = None) -> dict:
    """Stage 4a: Batched MMseqs2-GPU MSA search across the 4 AF3 *_pad databases (parallel across GPUs)."""
    workdir = Path(workdir)
    faa_path = workdir / "integrated" / "defense_proteins.faa"
    if not faa_path.is_file():
        raise FileNotFoundError(f"Missing candidate protein FASTA: {faa_path}")

    out_dir = workdir / "structure"
    msa_dir = out_dir / "msa"
    msa_dir.mkdir(parents=True, exist_ok=True)

    all_records = _read_protein_fasta(faa_path)
    records, prostt5_handled = _select_fold_targets(workdir, cfg, all_records)
    if prostt5_handled:
        print(
            f"[msa] Smart fold mode: {len(records)} DF/GeneCLR/DP candidates missed by ProstT5 -> full 4-DB MSA "
            f"(skipping {len(prostt5_handled)} already confirmed by ProstT5 3Di).",
            flush=True,
        )
    if not records:
        pd.DataFrame(columns=["gene_id", "aa_len", "msa_depth"]).to_csv(
            out_dir / "msa_stats.tsv", sep="\t", index=False
        )
        (out_dir / "msa.done").write_text("ok\n", encoding="utf-8")
        print("[msa] 0 candidate proteins require MSA; skipped search.", flush=True)
        return {"n_proteins": 0}

    mmseqs_bin = str(cfg["mmseqs_bin"])
    msa_dbs: dict[str, str] = dict(cfg["msa_dbs"])
    gpu_ids = list(gpus) if gpus else _parse_gpu_list(cfg)
    total_threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or cfg.get("msa_threads", 16))
    n_workers = max(1, min(len(gpu_ids), len(msa_dbs)))
    threads_per_worker = str(max(2, total_threads // n_workers))
    max_seqs_per_db = int(cfg.get("msa_max_seqs_per_db", 2000))
    max_total_seqs = int(cfg.get("msa_max_total_seqs", 1024))
    evalue = str(cfg.get("msa_evalue", "0.0001"))
    use_gpu = int(cfg.get("msa_use_gpu", 1))

    missing_dbs = [f"{name}={path}" for name, path in msa_dbs.items() if not Path(path).exists()]
    if missing_dbs:
        raise FileNotFoundError(f"Missing MMseqs2 MSA database(s): {', '.join(missing_dbs)}")

    seq_by_id = {gid: seq for gid, seq in records}
    # Incremental resume: skip proteins whose .a3m already exists and is non-empty!
    existing_records: list[tuple[str, str]] = []
    todo_records: list[tuple[str, str]] = []
    for gid, seq in records:
        out_a3m = msa_dir / f"{_safe_filename(gid)}.a3m"
        if out_a3m.is_file() and out_a3m.stat().st_size > 10:
            existing_records.append((gid, seq))
        else:
            todo_records.append((gid, seq))

    if existing_records and todo_records:
        print(
            f"[msa] Incremental mode: reusing {len(existing_records)} existing MSAs, "
            f"searching {len(todo_records)} new candidate proteins...",
            flush=True,
        )
    elif existing_records and not todo_records:
        print(f"[msa] All {len(existing_records)} candidate MSAs already exist; skipping MMseqs2 search.", flush=True)

    merged_hits: dict[str, list[tuple[str, str]]] = {gid: [] for gid, _ in todo_records}
    seen_seqs: dict[str, set[str]] = {gid: {seq} for gid, seq in todo_records}
    per_db_counts: dict[str, dict[str, int]] = {
        gid: {db_name: 0 for db_name in msa_dbs} for gid, _ in todo_records
    }

    if todo_records:
        with tempfile.TemporaryDirectory(prefix="dh_msa_", dir=str(out_dir)) as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            clean_faa = tmp_root / "queries.faa"
            with open(clean_faa, "w", encoding="utf-8") as fh:
                for gid, seq in todo_records:
                    fh.write(f">{gid}\n{seq}\n")

            qdb = tmp_root / "query_db"
            subprocess.run([mmseqs_bin, "createdb", str(clean_faa), str(qdb)], check=True)

            key_to_gid: dict[str, str] = {}
            for line in Path(f"{qdb}.lookup").read_text(encoding="utf-8").splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    key_to_gid[parts[0].strip()] = parts[1].strip()

            def _search_one_db(db_name: str, db_path: str, gpu_id: str) -> dict[str, list[tuple[str, str]]]:
                t0 = time.monotonic()
                db_work = tmp_root / f"db_{db_name}"
                db_work.mkdir(parents=True, exist_ok=True)
                res_db = db_work / "res_db"
                search_tmp = db_work / "search_tmp"
                msa_db = db_work / "msa_db"
                unpacked = db_work / "unpacked"

                env = dict(os.environ)
                if use_gpu:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

                search_cmd = [
                    mmseqs_bin, "search", str(qdb), str(db_path), str(res_db), str(search_tmp),
                    "--threads", threads_per_worker,
                    "-e", evalue,
                    "--num-iterations", "1",
                    "--max-seqs", str(max_seqs_per_db),
                    "-a",
                    "--gpu", str(use_gpu),
                ]
                print(
                    f"[msa] [GPU {gpu_id}] Searching {len(todo_records)} proteins against {db_name} ({threads_per_worker} thr)...",
                    flush=True,
                )
                subprocess.run(search_cmd, check=True, env=env)

                r2m_cmd = [
                    mmseqs_bin, "result2msa", str(qdb), str(db_path), str(res_db), str(msa_db),
                    "--msa-format-mode", "5",
                    "--threads", threads_per_worker,
                ]
                subprocess.run(r2m_cmd, check=True, env=env)

                unpacked.mkdir(parents=True, exist_ok=True)
                unpack_cmd = [
                    mmseqs_bin, "unpackdb", str(msa_db), str(unpacked),
                    "--unpack-name-mode", "0",
                    "--unpack-suffix", ".a3m",
                ]
                subprocess.run(unpack_cmd, check=True, env=env)

                db_hits: dict[str, list[tuple[str, str]]] = {}
                total_found = 0
                for a3m_file in unpacked.glob("*.a3m"):
                    gid = key_to_gid.get(a3m_file.stem)
                    if gid is None or gid not in seq_by_id:
                        continue
                    qlen = len(seq_by_id[gid])
                    entries = _parse_a3m_entries(a3m_file.read_text(encoding="utf-8", errors="ignore"))
                    parsed_hits = []
                    for hdr, aligned in entries[1:]:
                        stripped = _strip_insertions(aligned)
                        if len(stripped) == qlen:
                            parsed_hits.append((hdr, aligned, stripped))
                    db_hits[gid] = parsed_hits
                    total_found += len(parsed_hits)

                shutil.rmtree(db_work, ignore_errors=True)
                print(
                    f"[msa] [GPU {gpu_id}] {db_name}: {total_found} hits in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
                return db_hits

            db_items = list(msa_dbs.items())
            db_results: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
            if n_workers == 1:
                for db_name, db_path in db_items:
                    db_results[db_name] = _search_one_db(db_name, db_path, gpu_ids[0])
            else:
                print(f"[msa] Launching {n_workers} parallel MMseqs2-GPU workers on GPUs {gpu_ids[:n_workers]}", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futs = {
                        ex.submit(_search_one_db, db_name, db_path, gpu_ids[idx % len(gpu_ids)]): db_name
                        for idx, (db_name, db_path) in enumerate(db_items)
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        db_name = futs[fut]
                        db_results[db_name] = fut.result()

            # Merge deterministically in configured DB order
            for db_name, _ in db_items:
                for gid, hits in db_results.get(db_name, {}).items():
                    for hdr, aligned, stripped in hits:
                        if stripped in seen_seqs[gid]:
                            continue
                        seen_seqs[gid].add(stripped)
                        merged_hits[gid].append((f"{db_name}|{hdr}", aligned))
                        per_db_counts[gid][db_name] += 1

    # Write newly generated .a3m files and compile complete msa_stats.tsv (existing + new)
    todo_set = {gid for gid, _ in todo_records}
    stats_rows: list[dict] = []
    for gid, seq in records:
        safe = _safe_filename(gid)
        out_a3m = msa_dir / f"{safe}.a3m"
        if gid in todo_set:
            hits = merged_hits[gid][: max(0, max_total_seqs - 1)]
            with open(out_a3m, "w", encoding="utf-8") as fh:
                fh.write(f">{gid}\n{seq}\n")
                for hdr, aligned in hits:
                    fh.write(f">{hdr}\n{aligned}\n")
            depth = 1 + len(hits)
            row = {"gene_id": gid, "aa_len": len(seq), "msa_depth": depth, "a3m_file": out_a3m.name}
            for db_name in msa_dbs:
                row[f"{db_name}_hits"] = per_db_counts[gid][db_name]
        else:
            depth = sum(1 for line in out_a3m.read_text(encoding="utf-8", errors="ignore").splitlines() if line.startswith(">"))
            row = {"gene_id": gid, "aa_len": len(seq), "msa_depth": max(1, depth), "a3m_file": out_a3m.name}
            for db_name in msa_dbs:
                row[f"{db_name}_hits"] = np.nan
        stats_rows.append(row)

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "msa_stats.tsv", sep="\t", index=False)
    (out_dir / "msa.done").write_text("ok\n", encoding="utf-8")
    print(f"[msa] Done: {len(records)} MSAs written to {msa_dir}", flush=True)
    return {"n_proteins": len(records), "median_depth": float(stats_df["msa_depth"].median())}


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_fold(
    workdir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    config_path: str | None = None,
) -> dict:
    """Stage 4b: Persistent single-load ESMFold2 folding with A3M MSA injection (supports multi-GPU sharding)."""
    # Ensure shared offline ESMFold2 HF cache is configured before importing transformers/esm
    esmfold2_root = Path(cfg.get("esmfold2_root", "/opt/esmfold2"))
    os.environ["HF_HOME"] = str(esmfold2_root / "hf-cache")
    os.environ["HF_HUB_CACHE"] = str(esmfold2_root / "hf-cache" / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    workdir = Path(workdir)
    faa_path = workdir / "integrated" / "defense_proteins.faa"
    if not faa_path.is_file():
        raise FileNotFoundError(f"Missing candidate protein FASTA: {faa_path}")

    out_dir = workdir / "structure"
    cifs_dir = out_dir / "cifs"
    msa_dir = out_dir / "msa"
    cifs_dir.mkdir(parents=True, exist_ok=True)

    all_records = _read_protein_fasta(faa_path)
    if not all_records:
        if num_shards == 1:
            pd.DataFrame(
                columns=["gene_id", "aa_len", "msa_depth", "fold_plddt", "fold_ptm", "fold_sec", "fold_status", "cif_file"]
            ).to_csv(out_dir / "fold_metrics.tsv", sep="\t", index=False)
            (out_dir / "fold.done").write_text("ok\n", encoding="utf-8")
        print("[fold] 0 candidate proteins; skipped folding.", flush=True)
        return {"n_folded": 0}

    records, prostt5_handled = _select_fold_targets(workdir, cfg, all_records)
    if num_shards == 1 and prostt5_handled:
        print(
            f"[fold] Smart fold mode: folding {len(records)} DF/GeneCLR/DP candidates missed by ProstT5 "
            f"(full ESMFold2: {int(cfg.get('fold_num_loops', 3))} loops / {int(cfg.get('fold_num_sampling_steps', 50))} steps; "
            f"skipping {len(prostt5_handled)} ProstT5-confirmed proteins).",
            flush=True,
        )

    max_len = int(cfg.get("fold_max_len", 1500))
    num_loops = int(cfg.get("fold_num_loops", 3))
    num_steps = int(cfg.get("fold_num_sampling_steps", 50))
    lm_dropout = float(cfg.get("fold_lm_dropout", 0.3))
    max_msa_seqs = int(cfg.get("fold_max_msa_seqs", 512))
    seed = int(cfg.get("fold_seed", 0))

    msa_depths: dict[str, int] = {}
    msa_stats_path = out_dir / "msa_stats.tsv"
    if msa_stats_path.is_file():
        ms_df = pd.read_csv(msa_stats_path, sep="\t")
        for r in ms_df.itertuples(index=False):
            msa_depths[str(r.gene_id)] = int(r.msa_depth)

    pending: list[tuple[str, str]] = []
    for gid, seq in records:
        safe = _safe_filename(gid)
        cif_path = cifs_dir / f"{safe}.cif"
        meta_path = cifs_dir / f"{safe}.metrics.json"
        if cif_path.is_file() and meta_path.is_file():
            continue
        if len(seq) > max_len:
            continue
        pending.append((gid, seq))

    # Multi-GPU parent dispatcher: fan out length-balanced shards across GPUs in parallel!
    gpu_ids = list(gpus) if gpus else _parse_gpu_list(cfg)
    if num_shards == 1 and len(gpu_ids) > 1 and len(pending) > 1:
        active_gpus = gpu_ids[: min(len(gpu_ids), len(pending))]
        repo_root = Path(__file__).resolve().parent.parent
        py_exe = str(cfg.get("python_esmfold2") or sys.executable)
        print(
            f"[fold] Dispatching {len(pending)} proteins across {len(active_gpus)} GPUs ({','.join(active_gpus)})...",
            flush=True,
        )
        procs: list[tuple[str, subprocess.Popen]] = []
        for s_idx, gid_gpu in enumerate(active_gpus):
            cmd = [
                py_exe, "-m", "defensehub.stages", "fold",
                "--workdir", str(workdir),
                "--shard-index", str(s_idx),
                "--num-shards", str(len(active_gpus)),
            ]
            if config_path:
                cmd.extend(["--config", str(config_path)])
            env = dict(os.environ)
            env["PYTHONPATH"] = str(repo_root)
            env["CUDA_VISIBLE_DEVICES"] = str(gid_gpu)
            env["DEFENSEHUB_GPUS"] = str(gid_gpu)
            procs.append((gid_gpu, subprocess.Popen(cmd, cwd=str(repo_root), env=env)))
        failed = []
        for gid_gpu, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((gid_gpu, rc))
        if failed:
            raise RuntimeError(f"ESMFold2 shard worker(s) failed: {failed}")
        # Clear pending so parent falls through directly to writing consolidated fold_metrics.tsv + fold.done
        pending = []

    # Sort deterministically by length and take this shard's round-robin slice for load balance
    pending.sort(key=lambda item: (len(item[1]), item[0]))
    if num_shards > 1:
        pending = [item for idx, item in enumerate(pending) if idx % num_shards == shard_index]

    if pending:
        import torch
        from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
        from esm.utils.msa import MSA
        from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for ESMFold2 folding")
        device = torch.device("cuda:0")
        tag = f"[fold shard {shard_index + 1}/{num_shards} GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '0')}]" if num_shards > 1 else "[fold]"
        t_load = time.monotonic()
        print(f"{tag} Loading biohub/ESMFold2 once on {torch.cuda.get_device_name(device)} for {len(pending)} proteins...", flush=True)
        model = ESMFold2Model.from_pretrained("biohub/ESMFold2", local_files_only=True).to(device).eval()
        builder = ESMFold2InputBuilder()
        print(f"{tag} Model loaded in {time.monotonic() - t_load:.1f}s", flush=True)

        for i, (gid, seq) in enumerate(pending, start=1):
            safe = _safe_filename(gid)
            cif_path = cifs_dir / f"{safe}.cif"
            meta_path = cifs_dir / f"{safe}.metrics.json"
            a3m_path = msa_dir / f"{safe}.a3m"

            msa_obj = None
            depth = msa_depths.get(gid, 1)
            if a3m_path.is_file():
                try:
                    msa_obj = MSA.from_a3m(
                        a3m_path, remove_insertions=True, max_sequences=max_msa_seqs
                    )
                    depth = int(msa_obj.depth)
                except Exception as exc:
                    print(f"{tag} Warning: failed to load MSA for {gid} ({exc}); falling back to single-sequence.", flush=True)
                    msa_obj = None
                    depth = 1

            t0 = time.monotonic()
            try:
                inp = StructurePredictionInput(
                    sequences=[ProteinInput(id="A", sequence=seq, msa=msa_obj)]
                )
                with torch.no_grad():
                    res = builder.fold(
                        model,
                        inp,
                        num_loops=num_loops,
                        num_sampling_steps=num_steps,
                        num_diffusion_samples=1,
                        seed=seed,
                        lm_dropout=lm_dropout,
                        complex_id=safe,
                    )
                torch.cuda.synchronize(device)
                sample_out = res[0] if isinstance(res, list) else res
                _atomic_write_text(cif_path, sample_out.complex.to_mmcif())
                plddt_100 = float(sample_out.plddt.mean()) * 100.0
                ptm = None if sample_out.ptm is None else float(sample_out.ptm)
                elapsed = time.monotonic() - t0
                meta = {
                    "gene_id": gid,
                    "aa_len": len(seq),
                    "msa_depth": depth,
                    "fold_plddt": round(plddt_100, 2),
                    "fold_ptm": None if ptm is None else round(ptm, 4),
                    "fold_sec": round(elapsed, 2),
                    "fold_status": "ok",
                    "cif_file": cif_path.name,
                }
                _atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
                print(
                    f"{tag} ({i}/{len(pending)}) {gid} len={len(seq)} msa={depth} "
                    f"pLDDT={plddt_100:.1f} pTM={meta['fold_ptm']} ({elapsed:.1f}s)",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                meta = {
                    "gene_id": gid,
                    "aa_len": len(seq),
                    "msa_depth": depth,
                    "fold_plddt": None,
                    "fold_ptm": None,
                    "fold_sec": round(time.monotonic() - t0, 2),
                    "fold_status": "oom",
                    "cif_file": "",
                }
                _atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
                print(f"{tag} ({i}/{len(pending)}) {gid} len={len(seq)} OOM; continuing.", flush=True)
            finally:
                if len(seq) >= 600:
                    torch.cuda.empty_cache()

    # Shard workers exit here; only the parent (num_shards == 1) consolidates metrics and writes fold.done
    if num_shards > 1:
        return {"shard_index": shard_index, "num_shards": num_shards}

    # Collect consolidated fold_metrics.tsv across all candidate proteins
    rows: list[dict] = []
    for gid, seq in all_records:
        safe = _safe_filename(gid)
        meta_path = cifs_dir / f"{safe}.metrics.json"
        if gid in prostt5_handled and not meta_path.is_file():
            rows.append({
                "gene_id": gid,
                "aa_len": len(seq),
                "msa_depth": msa_depths.get(gid, 0),
                "fold_plddt": None,
                "fold_ptm": None,
                "fold_sec": 0.0,
                "fold_status": "prostt5_3di",
                "cif_file": "",
            })
        elif meta_path.is_file():
            rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
        elif len(seq) > max_len:
            rows.append({
                "gene_id": gid,
                "aa_len": len(seq),
                "msa_depth": msa_depths.get(gid, 1),
                "fold_plddt": None,
                "fold_ptm": None,
                "fold_sec": 0.0,
                "fold_status": f"skipped_gt_{max_len}aa",
                "cif_file": "",
            })
        else:
            rows.append({
                "gene_id": gid,
                "aa_len": len(seq),
                "msa_depth": msa_depths.get(gid, 1),
                "fold_plddt": None,
                "fold_ptm": None,
                "fold_sec": 0.0,
                "fold_status": "missing",
                "cif_file": "",
            })

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "fold_metrics.tsv", sep="\t", index=False)
    (out_dir / "fold.done").write_text("ok\n", encoding="utf-8")
    n_ok = int((metrics_df["fold_status"] == "ok").sum())
    n_p5 = int((metrics_df["fold_status"] == "prostt5_3di").sum())
    print(f"[fold] Finished: {n_ok} ESMFold2 folded, {n_p5} ProstT5-3Di handled (of {len(all_records)} total) -> {cifs_dir}", flush=True)
    return {"n_total": len(all_records), "n_folded": n_ok, "n_prostt5_3di": n_p5}


def _classify_structure(
    plddt: float | None,
    tmscore: float | None,
    evalue: float | None,
    fold_status: str,
    *,
    in_df_system: bool = False,
    target_activity: str = "Defense",
) -> str:
    if fold_status == "prostt5_3di":
        is_adf = str(target_activity).strip().lower() == "antidefense"
        return "ProstT5_Antidefense_Fold" if is_adf else "ProstT5_Defense_Fold"
    if fold_status != "ok":
        return "Not_Folded"
    has_tm = tmscore is not None and np.isfinite(tmscore)
    has_ev = evalue is not None and np.isfinite(evalue)
    is_adf = str(target_activity).strip().lower() == "antidefense"
    if has_tm and has_ev and tmscore >= 0.5 and evalue <= 1e-3:
        return "Known_Antidefense_Fold" if is_adf else "Known_Defense_Fold"
    if (has_tm and tmscore >= 0.4) or (has_ev and evalue <= 1e-2):
        return "Remote_Antidefense_Fold" if is_adf else "Remote_Defense_Fold"
    if plddt is not None and np.isfinite(plddt) and plddt >= 60.0:
        return "Known_NotInDB" if in_df_system else "Putative_Novel_Fold"
    return "LowConf_Structure"


def _enrich_integrated_outputs(workdir: Path, struct_df: pd.DataFrame, sample: str | None = None) -> None:
    """Merge structure/Foldseek annotations back into integrated/ tables, report.md, and browser HTML."""
    int_dir = workdir / "integrated"
    cand_path = int_dir / "defense_genes_all_candidates.tsv"
    sys_path = int_dir / "defense_systems_integrated.tsv"
    all_path = int_dir / "all_genes_integrated.tsv"
    sum_path = int_dir / "summary.json"
    rep_path = int_dir / "report.md"

    if not cand_path.is_file() or not sys_path.is_file() or not all_path.is_file():
        return

    struct_cols = [
        "msa_depth", "fold_plddt", "fold_ptm", "fold_status",
        "fs_activity", "fs_defense_system", "fs_defense_subsystem", "fs_defense_gene",
        "fs_tmscore", "fs_evalue", "fs_fident", "struct_class",
    ]
    present_cols = [c for c in struct_cols if c in struct_df.columns]
    sub = struct_df[["gene_id"] + present_cols].drop_duplicates(subset=["gene_id"])

    # Update candidate table
    cand_df = pd.read_csv(cand_path, sep="\t", dtype={"gene_id": str})
    cand_df = cand_df.drop(columns=[c for c in struct_cols if c in cand_df.columns])
    cand_df = cand_df.merge(sub, on="gene_id", how="left")
    cand_df.to_csv(cand_path, sep="\t", index=False)

    # Update all_genes table so browser has structure annotations for hover cards too
    all_df = pd.read_csv(all_path, sep="\t", dtype={"gene_id": str})
    all_df = all_df.drop(columns=[c for c in struct_cols if c in all_df.columns])
    all_df = all_df.merge(sub, on="gene_id", how="left")
    all_df.to_csv(all_path, sep="\t", index=False)

    # Update systems table with per-locus structural summary
    sys_df = pd.read_csv(sys_path, sep="\t", dtype={"system_id": str, "gene_ids": str})
    sys_struct_cols = ["mean_plddt", "fs_top_defense_system", "fs_max_tmscore", "struct_classes"]
    sys_df = sys_df.drop(columns=[c for c in sys_struct_cols if c in sys_df.columns])
    by_gid = {str(r["gene_id"]): r for r in sub.to_dict(orient="records")}

    mean_plddts, top_sys_list, max_tms, classes_list = [], [], [], []
    for _, row in sys_df.iterrows():
        gids = [g.strip() for g in str(row.get("gene_ids", "")).split(",") if g.strip()]
        recs = [by_gid[g] for g in gids if g in by_gid]
        plddts = [float(r["fold_plddt"]) for r in recs if pd.notna(r.get("fold_plddt"))]
        mean_plddts.append(round(float(np.mean(plddts)), 2) if plddts else np.nan)
        best_tm = np.nan
        best_sys = ""
        for r in recs:
            if r.get("struct_class") not in (
                "Known_Defense_Fold", "Remote_Defense_Fold", "ProstT5_Defense_Fold",
                "Known_Antidefense_Fold", "Remote_Antidefense_Fold", "ProstT5_Antidefense_Fold",
            ):
                continue
            tm = r.get("fs_tmscore")
            if pd.notna(tm) and (pd.isna(best_tm) or float(tm) > best_tm):
                best_tm = float(tm)
                best_sys = str(r.get("fs_defense_system") or "")
            elif not best_sys and str(r.get("fs_defense_system") or ""):
                best_sys = str(r.get("fs_defense_system") or "")
        top_sys_list.append(best_sys)
        max_tms.append(round(best_tm, 4) if pd.notna(best_tm) else np.nan)
        cls_vals = list(dict.fromkeys(
            str(r.get("struct_class")) for r in recs if pd.notna(r.get("struct_class")) and str(r.get("struct_class"))
        ))
        classes_list.append(";".join(cls_vals))

    sys_df["mean_plddt"] = mean_plddts
    sys_df["fs_top_defense_system"] = top_sys_list
    sys_df["fs_max_tmscore"] = max_tms
    sys_df["struct_classes"] = classes_list
    sys_df.to_csv(sys_path, sep="\t", index=False)

    # Update summary.json
    summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
    cls_counts = struct_df["struct_class"].value_counts().to_dict() if not struct_df.empty else {}
    summary["structure"] = {
        "n_candidates": int(len(struct_df)),
        "n_folded": int((struct_df["fold_status"] == "ok").sum()) if not struct_df.empty else 0,
        "struct_class_counts": {str(k): int(v) for k, v in cls_counts.items()},
    }
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Append/replace Structural Classification section in report.md
    if rep_path.is_file():
        rep_text = rep_path.read_text(encoding="utf-8")
        marker = "\n## Structural Folding & Defense Foldseek Classification"
        if marker in rep_text:
            rep_text = rep_text.split(marker, 1)[0].rstrip() + "\n"
        lines = [
            "",
            "## Structural Folding & Defense Foldseek Classification",
            f"- **Folded**: {summary['structure']['n_folded']}/{summary['structure']['n_candidates']} candidate proteins",
            "",
            "| Structural Class | Count |",
            "|---|---:|",
        ]
        for k, v in summary["structure"]["struct_class_counts"].items():
            lines.append(f"| {k} | {v} |")
        hits = struct_df[struct_df["struct_class"].isin(["Known_Defense_Fold", "Remote_Defense_Fold"])].copy()
        if not hits.empty:
            hits = hits.sort_values(by=["fs_tmscore", "fs_evalue"], ascending=[False, True]).head(25)
            lines.extend([
                "",
                "### Top Defense Structural Hits (Foldseek)",
                "| Gene ID | pLDDT | MSA Depth | Best Defense System | Best Defense Gene | TM-score | E-value | Class |",
                "|---|---:|---:|---|---|---:|---:|---|",
            ])
            for _, r in hits.iterrows():
                pl = f"{float(r['fold_plddt']):.1f}" if pd.notna(r["fold_plddt"]) else "-"
                tm = f"{float(r['fs_tmscore']):.3f}" if pd.notna(r["fs_tmscore"]) else "-"
                ev = f"{float(r['fs_evalue']):.2e}" if pd.notna(r["fs_evalue"]) else "-"
                lines.append(
                    f"| {r['gene_id']} | {pl} | {int(r['msa_depth']) if pd.notna(r['msa_depth']) else 1} | "
                    f"{r['fs_defense_system']} | {r['fs_defense_gene']} | {tm} | {ev} | {r['struct_class']} |"
                )
        rep_path.write_text(rep_text + "\n".join(lines) + "\n", encoding="utf-8")

    # Regenerate track browser HTML so tooltips show Foldseek + pLDDT immediately
    from .browser import write_genome_browser_html
    from .integrate import _load_genome_fasta_from_gff

    _, seq_lengths = _load_genome_fasta_from_gff(workdir)
    write_genome_browser_html(all_df, sys_df, summary, seq_lengths, int_dir / "defense_browser.html")


def run_foldseek(workdir: Path, cfg: dict, sample: str | None = None) -> dict:
    """Stage 4c: Run Foldseek easy-search against the Defense-only structural DB and classify."""
    workdir = Path(workdir)
    out_dir = workdir / "structure"
    cifs_dir = out_dir / "cifs"
    metrics_path = out_dir / "fold_metrics.tsv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing fold metrics: {metrics_path}")

    metrics_df = pd.read_csv(metrics_path, sep="\t", dtype={"gene_id": str})
    foldseek_bin = str(cfg["foldseek_bin"])
    db_prefix = Path(cfg["defense_foldseek_db"])
    meta_tsv = db_prefix.parent / "metadata.tsv"
    if not db_prefix.exists():
        raise FileNotFoundError(
            f"Defense Foldseek DB not found at {db_prefix}. Run `defensehub build-defense-db` first."
        )

    meta_by_target: dict[str, dict] = {}
    if meta_tsv.is_file():
        mdf = pd.read_csv(meta_tsv, sep="\t", dtype=str).fillna("")
        for r in mdf.to_dict(orient="records"):
            meta_by_target[r["target_id"]] = r
            if r.get("filename"):
                meta_by_target[Path(r["filename"]).stem] = r
                meta_by_target[r["filename"]] = r

    cif_files = sorted(cifs_dir.glob("*.cif"))
    raw_hits_path = out_dir / "foldseek_defense.tsv"
    fs_cols = [
        "query", "target", "fident", "alnlen", "evalue", "bits",
        "alntmscore", "qtmscore", "ttmscore", "qcov", "tcov", "lddt",
    ]

    if cif_files:
        threads = str(os.environ.get("SLURM_CPUS_PER_TASK") or cfg.get("foldseek_threads", 4))
        evalue = str(cfg.get("foldseek_evalue", "0.1"))
        with tempfile.TemporaryDirectory(prefix="dh_fs_", dir=str(out_dir)) as tmp_dir:
            cmd = [
                foldseek_bin, "easy-search",
                str(cifs_dir), str(db_prefix), str(raw_hits_path), tmp_dir,
                "--format-output", ",".join(fs_cols),
                "-e", evalue,
                "--threads", threads,
            ]
            print(f"[foldseek] Searching {len(cif_files)} structures against {db_prefix}...", flush=True)
            subprocess.run(cmd, check=True)
    else:
        raw_hits_path.write_text("", encoding="utf-8")

    # Parse Foldseek raw TSV and pick best hit per query (highest alntmscore, then lowest evalue, highest bits)
    best_hit: dict[str, dict] = {}
    if raw_hits_path.is_file() and raw_hits_path.stat().st_size > 0:
        fs_df = pd.read_csv(raw_hits_path, sep="\t", names=fs_cols)
        # Foldseek strips or appends chain suffix like `_A` to mmCIF stems -> map back cleanly
        safe_to_gid = {_safe_filename(gid): gid for gid in metrics_df["gene_id"].astype(str)}
        fs_df["alntmscore"] = pd.to_numeric(fs_df["alntmscore"], errors="coerce")
        fs_df["evalue"] = pd.to_numeric(fs_df["evalue"], errors="coerce")
        fs_df["bits"] = pd.to_numeric(fs_df["bits"], errors="coerce")
        fs_df["fident"] = pd.to_numeric(fs_df["fident"], errors="coerce")
        fs_df = fs_df.sort_values(
            by=["alntmscore", "evalue", "bits"], ascending=[False, True, False], kind="mergesort"
        )
        for r in fs_df.to_dict(orient="records"):
            raw_q = str(r["query"])
            q_stem = raw_q.replace(".cif", "")
            gid = safe_to_gid.get(q_stem)
            if gid is None and "_" in q_stem:
                # Try stripping trailing chain suffix (e.g. `_A`)
                cand_stem = q_stem.rsplit("_", 1)[0]
                gid = safe_to_gid.get(cand_stem)
            if gid is None or gid in best_hit:
                continue
            raw_t = str(r["target"])
            t_key = raw_t.replace(".pdb", "").replace(".cif", "")
            t_meta = meta_by_target.get(raw_t) or meta_by_target.get(t_key) or (
                meta_by_target.get(t_key.rsplit("_", 1)[0]) if "_" in t_key else None
            ) or {}
            best_hit[gid] = {
                "fs_target": raw_t,
                "fs_activity": t_meta.get("activity") or "Defense",
                "fs_defense_system": t_meta.get("system", t_key),
                "fs_defense_subsystem": t_meta.get("subsystem", ""),
                "fs_defense_gene": t_meta.get("gene_name", t_key),
                "fs_tmscore": float(r["alntmscore"]) if pd.notna(r["alntmscore"]) else np.nan,
                "fs_evalue": float(r["evalue"]) if pd.notna(r["evalue"]) else np.nan,
                "fs_fident": float(r["fident"]) if pd.notna(r["fident"]) else np.nan,
                "fs_bits": float(r["bits"]) if pd.notna(r["bits"]) else np.nan,
            }

    # Check which genes belong to DefenseFinder known systems so they aren't mislabeled as Putative_Novel_Fold
    df_sys_gids: set[str] = set()
    cand_tsv = workdir / "integrated" / "defense_genes_all_candidates.tsv"
    if cand_tsv.is_file():
        cdf = pd.read_csv(cand_tsv, sep="\t", usecols=lambda c: c in ("gene_id", "in_df_system"), dtype={"gene_id": str})
        if "in_df_system" in cdf.columns:
            df_sys_gids = set(cdf.loc[cdf["in_df_system"].astype(str).str.lower().isin(["true", "1"]), "gene_id"])

    # Load optional ProstT5-Foldseek annotations for `prostt5_3di` (smart-skipped) or OOM fallback genes
    p5_by_gid: dict[str, dict] = {}
    p5_tsv = workdir / "prostt5" / "prostt5_defense.tsv"
    if p5_tsv.is_file() and p5_tsv.stat().st_size > 0:
        p5_df = pd.read_csv(p5_tsv, sep="\t", dtype={"gene_id": str})
        for pr in p5_df.to_dict(orient="records"):
            ev_v = pd.to_numeric(pr.get("p5_evalue"), errors="coerce")
            if pd.notna(ev_v) and float(ev_v) <= 1e-5 and str(pr.get("p5_defense_system") or ""):
                p5_by_gid[str(pr["gene_id"])] = {
                    "fs_target": str(pr.get("p5_target") or ""),
                    "fs_activity": str(pr.get("p5_activity") or "Defense"),
                    "fs_defense_system": str(pr.get("p5_defense_system") or ""),
                    "fs_defense_subsystem": str(pr.get("p5_defense_subsystem") or ""),
                    "fs_defense_gene": str(pr.get("p5_defense_gene") or ""),
                    "fs_tmscore": np.nan,
                    "fs_evalue": float(ev_v),
                    "fs_fident": float(pr["p5_fident"]) if pd.notna(pr.get("p5_fident")) else np.nan,
                }

    ann_rows: list[dict] = []
    for r in metrics_df.to_dict(orient="records"):
        gid = str(r["gene_id"])
        status = str(r.get("fold_status", "missing"))
        hit = best_hit.get(gid, {})
        # Use ProstT5-Foldseek annotation for smart-skipped (`prostt5_3di`) or OOM giant proteins
        if status == "prostt5_3di" and gid in p5_by_gid:
            hit = p5_by_gid[gid]
        elif status != "ok" and gid in p5_by_gid:
            hit = p5_by_gid[gid]
            status = "prostt5_3di"
        plddt = float(r["fold_plddt"]) if pd.notna(r.get("fold_plddt")) else None
        tm = hit.get("fs_tmscore")
        ev = hit.get("fs_evalue")
        t_act = hit.get("fs_activity", "Defense")
        sclass = _classify_structure(
            plddt, tm, ev, status, in_df_system=(gid in df_sys_gids), target_activity=t_act
        )
        sig_hit = sclass in (
            "Known_Defense_Fold", "Remote_Defense_Fold", "ProstT5_Defense_Fold",
            "Known_Antidefense_Fold", "Remote_Antidefense_Fold", "ProstT5_Antidefense_Fold",
        )
        ann_rows.append({
            "gene_id": gid,
            "aa_len": r.get("aa_len"),
            "msa_depth": r.get("msa_depth"),
            "fold_plddt": r.get("fold_plddt"),
            "fold_ptm": r.get("fold_ptm"),
            "fold_status": status,
            "fs_target": hit.get("fs_target", "") if sig_hit else "",
            "fs_activity": t_act if sig_hit else "",
            "fs_defense_system": hit.get("fs_defense_system", "") if sig_hit else "",
            "fs_defense_subsystem": hit.get("fs_defense_subsystem", "") if sig_hit else "",
            "fs_defense_gene": hit.get("fs_defense_gene", "") if sig_hit else "",
            "fs_tmscore": tm if (sig_hit and tm is not None) else np.nan,
            "fs_evalue": ev if (sig_hit and ev is not None) else np.nan,
            "fs_fident": hit.get("fs_fident", np.nan) if sig_hit else np.nan,
            "struct_class": sclass,
        })

    ann_df = pd.DataFrame(ann_rows)
    ann_df.to_csv(out_dir / "structure_annotations.tsv", sep="\t", index=False)

    # Enrich integrated/ outputs and Track Browser HTML
    _enrich_integrated_outputs(workdir, ann_df, sample=sample)

    (out_dir / "foldseek.done").write_text("ok\n", encoding="utf-8")
    counts = ann_df["struct_class"].value_counts().to_dict() if not ann_df.empty else {}
    print(f"[foldseek] Done: {len(ann_df)} proteins classified -> {counts}", flush=True)
    return {"n_total": len(ann_df), "counts": counts}
