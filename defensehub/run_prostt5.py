"""Stage 2d: Whole-genome ProstT5 (AA -> 3Di) + Foldseek screening against DefenseStructDB.

Runs 100% offline using the local Rostlab/ProstT5_fp16 encoder + official 2-layer CNN head
(zero SentencePiece dependency) with automatic multi-GPU sharding, then runs Foldseek 3Di+AA
search against DefenseHub's DefenseStructDB.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact SentencePiece + added_tokens vocabulary for Rostlab/ProstT5_fp16
_PAD_ID = 0
_EOS_ID = 1
_AA2FOLD_ID = 149
_AA_TO_ID: dict[str, int] = {
    "A": 3, "L": 4, "G": 5, "V": 6, "S": 7, "R": 8, "E": 9, "D": 10,
    "T": 11, "I": 12, "P": 13, "K": 14, "F": 15, "Q": 16, "N": 17,
    "Y": 18, "M": 19, "H": 20, "W": 21, "C": 22, "X": 23,
    # Official ProstT5 maps rare/ambiguous B, O, U, Z -> X (23)
    "B": 23, "O": 23, "U": 23, "Z": 23,
}
_3DI_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


class ProstT5CNN(nn.Module):
    """Official 2-layer CNN head mapping ProstT5 encoder embeddings (1024) -> 20 3Di states."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(1024, 32, kernel_size=(7, 1), padding=(3, 0)),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Conv2d(32, 20, kernel_size=(7, 1), padding=(3, 0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1).unsqueeze(dim=-1)
        return self.classifier(x).squeeze(dim=-1)


def _read_protein_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    buf: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_id is not None:
                    seq = "".join(buf).replace("*", "").strip().upper()
                    if seq:
                        records.append((cur_id, seq))
                cur_id = line[1:].strip().split()[0]
                buf = []
            elif cur_id is not None:
                buf.append(line.strip())
    if cur_id is not None:
        seq = "".join(buf).replace("*", "").strip().upper()
        if seq:
            records.append((cur_id, seq))
    return records


def _resolve_prostt5_snapshot(model_path: Path) -> Path:
    """Resolve either a direct HF snapshot directory or a HuggingFace cache root (models--Rostlab--ProstT5_fp16)."""
    model_path = Path(model_path)
    if (model_path / "config.json").is_file():
        return model_path
    snap_root = model_path / "snapshots"
    if snap_root.is_dir():
        snaps = sorted([p for p in snap_root.iterdir() if p.is_dir() and (p / "config.json").is_file()])
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(f"Could not find ProstT5 config.json under {model_path}")


def _encode_batch(seqs: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lens = [len(s) for s in seqs]
    max_toks = max(lens) + 2  # <AA2fold> + seq + </s>
    input_ids = torch.full((len(seqs), max_toks), _PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_toks), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, 0] = _AA2FOLD_ID
        for j, ch in enumerate(s):
            input_ids[i, j + 1] = _AA_TO_ID.get(ch, 23)
        input_ids[i, len(s) + 1] = _EOS_ID
        attn_mask[i, : len(s) + 2] = 1
    return input_ids.to(device), attn_mask.to(device), lens


def predict_3di_shard(
    records: list[tuple[str, str]],
    *,
    model_dir: Path,
    cnn_ckpt: Path,
    max_residues_per_batch: int = 8000,
    max_seq_len: int = 2000,
) -> dict[str, tuple[str, float]]:
    """Run ProstT5 Encoder + CNN on current CUDA device (or CPU) for a list of (gene_id, seq)."""
    from transformers import T5EncoderModel

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snap_dir = _resolve_prostt5_snapshot(model_dir)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    encoder = T5EncoderModel.from_pretrained(str(snap_dir), local_files_only=True, torch_dtype=dtype).to(device)
    encoder.eval()

    cnn = ProstT5CNN()
    ckpt = torch.load(str(cnn_ckpt), map_location="cpu", weights_only=True)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cnn.load_state_dict(state_dict)
    cnn = cnn.to(device=device, dtype=torch.float32)
    cnn.eval()

    # Sort descending by length for tight batch packing with minimal padding waste
    ordered = sorted(records, key=lambda r: len(r[1]), reverse=True)
    preds: dict[str, tuple[str, float]] = {}

    def _infer_one_chunk(chunk_seqs: list[str]) -> list[tuple[str, float]]:
        input_ids, attn_mask, lens = _encode_batch(chunk_seqs, device)
        with torch.no_grad():
            out = encoder(input_ids=input_ids, attention_mask=attn_mask)
            hidden = out.last_hidden_state.float()
            # Zero out EOS token per official ProstT5 encoder-only script
            mask_no_eos = attn_mask.clone()
            for idx, slen in enumerate(lens):
                mask_no_eos[idx, slen + 1] = 0
            hidden = hidden * mask_no_eos.unsqueeze(-1)
            hidden = hidden[:, 1:, :]  # drop <AA2fold>
            logits = cnn(hidden)  # (B, 20, L)
            probs = F.softmax(logits, dim=1)
            max_p, argmax_idx = probs.max(dim=1)
            max_p_np = max_p.cpu().numpy()
            idx_np = argmax_idx.cpu().numpy()
        res: list[tuple[str, float]] = []
        for i, slen in enumerate(lens):
            s3di = "".join(_3DI_ALPHABET[k] for k in idx_np[i, :slen])
            conf = float(np.mean(max_p_np[i, :slen])) if slen > 0 else 0.0
            res.append((s3di, round(conf, 4)))
        return res

    # Dynamic residue-budget batching; proteins > max_seq_len are split in overlapping windows and stitched
    i = 0
    n = len(ordered)
    while i < n:
        gid, seq = ordered[i]
        if len(seq) > max_seq_len:
            # Split long protein into max_seq_len chunks (rare in prokaryotes)
            s3di_parts: list[str] = []
            confs: list[float] = []
            for st in range(0, len(seq), max_seq_len):
                sub = seq[st : st + max_seq_len]
                p3, cf = _infer_one_chunk([sub])[0]
                s3di_parts.append(p3)
                confs.append(cf)
            preds[gid] = ("".join(s3di_parts), round(float(np.mean(confs)), 4))
            i += 1
            continue

        batch_ids: list[str] = []
        batch_seqs: list[str] = []
        max_l = len(seq)
        while i < n and len(ordered[i][1]) <= max_seq_len:
            cand_id, cand_seq = ordered[i]
            next_n = len(batch_seqs) + 1
            if batch_seqs and (next_n * max_l > max_residues_per_batch or next_n > 64):
                break
            batch_ids.append(cand_id)
            batch_seqs.append(cand_seq)
            i += 1

        try:
            batch_res = _infer_one_chunk(batch_seqs)
            for bid, bres in zip(batch_ids, batch_res):
                preds[bid] = bres
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # Graceful fallback: infer one-by-one
            for bid, bseq in zip(batch_ids, batch_seqs):
                preds[bid] = _infer_one_chunk([bseq])[0]

    return preds


def _run_shard_worker_cli(
    faa_path: Path,
    out_3di_faa: Path,
    out_conf_tsv: Path,
    model_dir: Path,
    cnn_ckpt: Path,
) -> None:
    recs = _read_protein_fasta(faa_path)
    t0 = time.monotonic()
    preds = predict_3di_shard(recs, model_dir=model_dir, cnn_ckpt=cnn_ckpt)
    with open(out_3di_faa, "w", encoding="utf-8") as fh, open(out_conf_tsv, "w", encoding="utf-8") as cf:
        cf.write("gene_id\tprostt5_3di_conf\n")
        for gid, seq in recs:
            s3di, conf = preds[gid]
            fh.write(f">{gid}\n{s3di}\n")
            cf.write(f"{gid}\t{conf}\n")
    print(f"[prostt5-worker] Predicted 3Di for {len(recs)} proteins in {time.monotonic() - t0:.1f}s", flush=True)


def run_prostt5_foldseek(
    workdir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    threads: int | None = None,
) -> dict:
    """Stage 2d: Run ProstT5 AA->3Di + Foldseek 3Di+AA search across ALL ORFs in prep/proteins.faa."""
    workdir = Path(workdir).resolve()
    faa_path = workdir / "prep" / "proteins.faa"
    if not faa_path.is_file():
        raise FileNotFoundError(f"Missing prep proteins FASTA: {faa_path}")

    out_dir = workdir / "prostt5"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(cfg["prostt5_model_dir"])
    cnn_ckpt = Path(cfg["prostt5_cnn_ckpt"])
    foldseek_bin = str(cfg["foldseek_bin"])
    mmseqs_bin = str(cfg["mmseqs_bin"])
    db_prefix = Path(cfg["defense_foldseek_db"])
    meta_tsv = db_prefix.parent / "metadata.tsv"

    records = _read_protein_fasta(faa_path)
    t0 = time.monotonic()
    if not records:
        pd.DataFrame(columns=[
            "gene_id", "prostt5_3di_conf", "p5_target", "p5_activity",
            "p5_defense_system", "p5_defense_subsystem", "p5_defense_gene",
            "p5_fident", "p5_alnlen", "p5_evalue", "p5_bits", "p5_qcov", "p5_tcov",
        ]).to_csv(out_dir / "prostt5_defense.tsv", sep="\t", index=False)
        (out_dir / "prostt5.done").write_text("ok\n", encoding="utf-8")
        return {"n_orfs": 0, "n_hits": 0}

    # 1. Predict 3Di for all ORFs (multi-GPU sharded if multiple GPUs provided)
    aa_clean_faa = out_dir / "proteins_clean.faa"
    s3di_faa = out_dir / "proteins_3di.faa"
    conf_tsv = out_dir / "prostt5_conf.tsv"

    gpu_ids = [str(g) for g in gpus] if gpus else []
    if len(gpu_ids) > 1 and len(records) >= 200:
        # Length-balanced round-robin sharding across GPUs
        sorted_recs = sorted(records, key=lambda r: len(r[1]), reverse=True)
        n_g = len(gpu_ids)
        shards: list[list[tuple[str, str]]] = [[] for _ in range(n_g)]
        for idx, rec in enumerate(sorted_recs):
            shards[idx % n_g].append(rec)

        print(f"[prostt5] Predicting 3Di for {len(records)} ORFs across {n_g} GPUs ({','.join(gpu_ids)})...", flush=True)
        with tempfile.TemporaryDirectory(prefix="dh_p5_", dir=str(out_dir)) as tmpd:
            tmp_path = Path(tmpd)

            def _launch_shard(s_idx: int, gpu_id: str) -> tuple[Path, Path]:
                in_f = tmp_path / f"s{s_idx}.faa"
                out_3 = tmp_path / f"s{s_idx}_3di.faa"
                out_c = tmp_path / f"s{s_idx}_conf.tsv"
                with open(in_f, "w", encoding="utf-8") as fh:
                    for gid, seq in shards[s_idx]:
                        fh.write(f">{gid}\n{seq}\n")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
                subprocess.run(
                    [
                        sys.executable, "-m", "defensehub.run_prostt5",
                        "--worker-in", str(in_f),
                        "--worker-3di", str(out_3),
                        "--worker-conf", str(out_c),
                        "--model-dir", str(model_dir),
                        "--cnn-ckpt", str(cnn_ckpt),
                    ],
                    check=True,
                    env=env,
                )
                return out_3, out_c

            s3di_by_id: dict[str, str] = {}
            conf_by_id: dict[str, float] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_g) as ex:
                futs = [ex.submit(_launch_shard, i, gpu_ids[i]) for i in range(n_g) if shards[i]]
                for fut in concurrent.futures.as_completed(futs):
                    o3, oc = fut.result()
                    for gid, s3 in _read_protein_fasta(o3):
                        s3di_by_id[gid] = s3
                    cdf = pd.read_csv(oc, sep="\t")
                    for _, r in cdf.iterrows():
                        conf_by_id[str(r["gene_id"])] = float(r["prostt5_3di_conf"])
    else:
        print(f"[prostt5] Predicting 3Di for {len(records)} ORFs...", flush=True)
        if len(gpu_ids) == 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        preds = predict_3di_shard(records, model_dir=model_dir, cnn_ckpt=cnn_ckpt)
        s3di_by_id = {gid: preds[gid][0] for gid, _ in records}
        conf_by_id = {gid: preds[gid][1] for gid, _ in records}

    # Write clean AA and matching 3Di FASTA in identical gene_id order!
    with open(aa_clean_faa, "w", encoding="utf-8") as f_aa, \
         open(s3di_faa, "w", encoding="utf-8") as f_3d, \
         open(conf_tsv, "w", encoding="utf-8") as f_cf:
        f_cf.write("gene_id\tprostt5_3di_conf\n")
        for gid, seq in records:
            f_aa.write(f">{gid}\n{seq}\n")
            f_3d.write(f">{gid}\n{s3di_by_id[gid]}\n")
            f_cf.write(f"{gid}\t{conf_by_id[gid]}\n")

    t_3di = time.monotonic() - t0
    print(f"[prostt5] 3Di prediction complete ({len(records)} ORFs) in {t_3di:.1f}s", flush=True)

    # 2. Build Foldseek query DB (AA + _ss 3Di) and run 3Di+AA search vs DefenseStructDB
    n_thr = str(threads or os.environ.get("SLURM_CPUS_PER_TASK") or cfg.get("prostt5_threads", 16))
    p5_evalue = str(cfg.get("prostt5_evalue", "1e-3"))
    p5_sens = str(cfg.get("prostt5_sensitivity", "7.5"))
    raw_hits = out_dir / "foldseek_prostt5_raw.tsv"
    fs_cols = ["query", "target", "fident", "alnlen", "evalue", "bits", "qcov", "tcov"]

    with tempfile.TemporaryDirectory(prefix="dh_p5_fs_", dir=str(out_dir)) as tmpd:
        tp = Path(tmpd)
        qdb = tp / "qdb"
        res_db = tp / "res_db"
        stmp = tp / "tmp"
        # --shuffle 0 guarantees identical numeric keys 0..N-1 between qdb (AA) and qdb_ss (3Di)!
        subprocess.run([mmseqs_bin, "createdb", str(aa_clean_faa), str(qdb), "--shuffle", "0", "-v", "1"], check=True)
        subprocess.run([mmseqs_bin, "createdb", str(s3di_faa), f"{qdb}_ss", "--shuffle", "0", "-v", "1"], check=True)
        # Remove unused _ss_h so Foldseek reads headers from qdb_h cleanly
        for extra in tp.glob("qdb_ss_h*"):
            extra.unlink()
        subprocess.run(
            [
                foldseek_bin, "search", str(qdb), str(db_prefix), str(res_db), str(stmp),
                "--alignment-type", "2",
                "-s", p5_sens,
                "-e", p5_evalue,
                "--threads", n_thr,
                "-v", "1",
            ],
            check=True,
        )
        subprocess.run(
            [
                foldseek_bin, "convertalis", str(qdb), str(db_prefix), str(res_db), str(raw_hits),
                "--format-output", ",".join(fs_cols),
                "--threads", n_thr,
                "-v", "1",
            ],
            check=True,
        )

    # 3. Map best hit per gene_id to DefenseStructDB metadata
    meta_by_target: dict[str, dict] = {}
    if meta_tsv.is_file():
        mdf = pd.read_csv(meta_tsv, sep="\t", dtype=str).fillna("")
        for r in mdf.to_dict(orient="records"):
            meta_by_target[r["target_id"]] = r
            if r.get("filename"):
                meta_by_target[Path(r["filename"]).stem] = r
                meta_by_target[r["filename"]] = r

    best_hit: dict[str, dict] = {}
    if raw_hits.is_file() and raw_hits.stat().st_size > 0:
        hdf = pd.read_csv(raw_hits, sep="\t", names=fs_cols)
        hdf["evalue"] = pd.to_numeric(hdf["evalue"], errors="coerce")
        hdf["bits"] = pd.to_numeric(hdf["bits"], errors="coerce")
        hdf["fident"] = pd.to_numeric(hdf["fident"], errors="coerce")
        hdf["qcov"] = pd.to_numeric(hdf["qcov"], errors="coerce")
        hdf["tcov"] = pd.to_numeric(hdf["tcov"], errors="coerce")
        hdf = hdf.sort_values(by=["evalue", "bits"], ascending=[True, False], kind="mergesort")
        for r in hdf.to_dict(orient="records"):
            gid = str(r["query"])
            if gid in best_hit:
                continue
            raw_t = str(r["target"])
            t_key = raw_t.replace(".pdb", "").replace(".cif", "")
            t_meta = meta_by_target.get(raw_t) or meta_by_target.get(t_key) or (
                meta_by_target.get(t_key.rsplit("_", 1)[0]) if "_" in t_key else None
            ) or {}
            best_hit[gid] = {
                "p5_target": raw_t,
                "p5_activity": t_meta.get("activity") or "Defense",
                "p5_defense_system": t_meta.get("system", t_key),
                "p5_defense_subsystem": t_meta.get("subsystem", ""),
                "p5_defense_gene": t_meta.get("gene_name", t_key),
                "p5_fident": float(r["fident"]) if pd.notna(r["fident"]) else np.nan,
                "p5_alnlen": int(r["alnlen"]) if pd.notna(r["alnlen"]) else 0,
                "p5_evalue": float(r["evalue"]) if pd.notna(r["evalue"]) else np.nan,
                "p5_bits": float(r["bits"]) if pd.notna(r["bits"]) else np.nan,
                "p5_qcov": float(r["qcov"]) if pd.notna(r["qcov"]) else np.nan,
                "p5_tcov": float(r["tcov"]) if pd.notna(r["tcov"]) else np.nan,
            }

    out_rows = []
    for gid, _ in records:
        h = best_hit.get(gid, {})
        out_rows.append({
            "gene_id": gid,
            "prostt5_3di_conf": conf_by_id.get(gid, np.nan),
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

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(out_dir / "prostt5_defense.tsv", sep="\t", index=False)
    (out_dir / "prostt5.done").write_text("ok\n", encoding="utf-8")
    total_s = time.monotonic() - t0
    print(
        f"[prostt5] Done in {total_s:.1f}s: {len(best_hit)}/{len(records)} ORFs hit DefenseStructDB (E<={p5_evalue})",
        flush=True,
    )
    return {"n_orfs": len(records), "n_hits": len(best_hit), "elapsed_sec": round(total_s, 1)}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="DefenseHub ProstT5 AA->3Di shard worker")
    ap.add_argument("--worker-in", required=True)
    ap.add_argument("--worker-3di", required=True)
    ap.add_argument("--worker-conf", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    args = ap.parse_args()
    _run_shard_worker_cli(
        Path(args.worker_in),
        Path(args.worker_3di),
        Path(args.worker_conf),
        Path(args.model_dir),
        Path(args.cnn_ckpt),
    )


if __name__ == "__main__":
    main()
