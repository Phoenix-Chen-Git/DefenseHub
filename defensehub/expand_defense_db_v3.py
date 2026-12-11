"""Expand DefenseStructDB v2.1 -> v3 with 4 comprehensive high-purity layers.

New v3 layers:
- Layer 4 (PADLOC v2 unique): PADLOC-DB HMMs not already strongly represented in DefenseStructDB v2.1
  (including PDC-* phage defense candidates & PADLOC-exclusive RM/TA/CRISPR/defense families).
- Layer 5 (Multi-Rep Structural Diversity): Up to 2 additional sequence-divergent (<35% identity)
  Swiss-Prot AFDB v6 representatives (pLDDT >= 75) per hyper-variable Defense+Cas HMM (0 GPU).
- Layer 6 (TADB 3.0 Experimental TA): Experimentally validated Type I-VII Toxin-Antitoxin proteins
  from TADB 3.0 (clustered at 50% id, deduplicated vs NetFlax/Wiki, AFDB + 4-GPU ESMFold2).
- Layer 7 (Antidefense, strictly isolated as activity='Antidefense'):
  - 7A: PHOLD AcrDB pre-folded full-atom-3Di representatives (all Verified + top 2 per Family).
  - 7B: DefenseFinder v3.1.0 178 Antidefense (ADF) HMMs (Anti-CBASS, Anti-Thoeris, Anti-RM,
        Anti-Hachiman, Anti-Gabija, Anti-Pycsar, Anti-CRISPR, etc.).
"""
from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd

from defensehub.expand_defense_db import (
    CAS_MODELS_DIR,
    DF_MODELS_DIR,
    PDB_MMCIF_DIR,
    PDB_SEQRES_FASTA,
    PHOLD_STRUCT_DB,
    SWISSPROT_AFDB_DIR,
    SWISSPROT_FASTA,
    _extract_uniprot_acc,
    _fetch_ebi_afdb_one,
    _parse_cas_definitions,
    _parse_df_definitions,
    _pdb_ca_plddt,
    _run_pyhmmer_top_candidates,
    _safe_id,
    extract_single_chain_mmcif,
)

PHOLD_ACR_TABLE = Path("/data1/shared/reference/phold_db/acrs_plddt_over_70_metadata.tsv")


def _write_fasta(records: list[tuple[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for sid, seq in records:
            fh.write(f">{sid}\n{seq}\n")


def _read_fasta_dict(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur_id: str | None = None
    buf: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(buf).replace("*", "").strip().upper()
                cur_id = line[1:].strip().split()[0]
                buf = []
            elif cur_id is not None:
                buf.append(line.strip())
    if cur_id is not None:
        seqs[cur_id] = "".join(buf).replace("*", "").strip().upper()
    return seqs


def extract_phold_acr_subdb(db_dir: Path, *, foldseek_bin: str, min_plddt: float = 75.0) -> dict:
    """Layer 7A: Extract curated PHOLD AcrDB full-atom-3Di representatives (activity='Antidefense')."""
    db_dir = Path(db_dir).resolve()
    acr_dir = db_dir / "acr_subdb"
    acr_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PHOLD_ACR_TABLE, sep="\t")
    df["pLDDT"] = pd.to_numeric(df["pLDDT"], errors="coerce").fillna(0.0)

    # Keep ALL Verified (pLDDT >= 70) + top 2 highest-pLDDT (>= min_plddt) per (Family, Anti_type)
    verified = df[df["classify"].astype(str) == "Verified"].copy()
    hq = df[df["pLDDT"] >= min_plddt].sort_values("pLDDT", ascending=False)
    top2 = hq.groupby(["Family", "Anti_type"], dropna=False).head(2)
    selected = pd.concat([verified, top2], ignore_index=True).drop_duplicates(subset=["reference"])

    wanted = {f"acr:{row['reference']}": row for _, row in selected.iterrows()}
    id_list_path = acr_dir / "acr_keys.txt"
    kept_keys: list[str] = []
    manifest_rows: list[dict] = []

    with open(f"{PHOLD_STRUCT_DB}.lookup", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            num_id, tid = parts[0], parts[1]
            if tid in wanted:
                row = wanted[tid]
                kept_keys.append(num_id)
                fam = str(row.get("Family") or "Acr")
                atype = str(row.get("Anti_type") or "")
                acc = str(row.get("Accession") or row["reference"])
                manifest_rows.append({
                    "target_id": tid,
                    "system": "Anti_CRISPR",
                    "subsystem": f"{fam}_{atype}".strip("_"),
                    "gene_name": f"{fam}__{acc}",
                    "source": "PHOLD_AcrDB",
                    "activity": "Antidefense",
                    "plddt": round(float(row["pLDDT"]), 2),
                    "filename": tid,
                    "original_file": str(PHOLD_STRUCT_DB),
                })

    id_list_path.write_text("\n".join(kept_keys) + "\n", encoding="utf-8")
    sub_prefix = acr_dir / "acr_db"
    for old in acr_dir.glob("acr_db*"):
        old.unlink()

    subprocess.run(
        [str(foldseek_bin), "createsubdb", str(id_list_path), str(PHOLD_STRUCT_DB), str(sub_prefix)],
        check=True,
    )
    # Compact header sub-DB explicitly so it never symlinks the 1.36M-entry PHOLD header DB
    for suf in ("_h", "_h.index", "_h.dbtype", ".lookup", ".source"):
        p = Path(f"{sub_prefix}{suf}")
        if p.is_symlink() or p.exists():
            p.unlink()
    subprocess.run(
        [str(foldseek_bin), "createsubdb", str(id_list_path), f"{PHOLD_STRUCT_DB}_h", f"{sub_prefix}_h"],
        check=True,
    )
    pd.DataFrame(manifest_rows).to_csv(db_dir / "acr_manifest.tsv", sep="\t", index=False)
    summary = {
        "n_acr_structures": len(manifest_rows),
        "n_acr_families": len({r["subsystem"] for r in manifest_rows}),
        "subdb_prefix": str(sub_prefix),
    }
    print(f"[v3-layer7a-acr] Extracted: {json.dumps(summary)}", flush=True)
    return summary


def _sharded_mmseqs_uniprot(
    query_pairs: list[tuple[str, str]],
    cfg: dict,
    work_dir: Path,
    *,
    db_key: str = "uniprot",
    gpus: list[str] | None = None,
    cpus: int = 24,
    max_seqs: int = 25,
    max_len: int = 2700,
    min_seq_id: float = 0.0,
) -> tuple[dict[str, str], dict[str, list[tuple[str, float, float]]]]:
    """Run 4-GPU sharded MMseqs2-GPU search of queries against a GPU-padded DB.

    Returns (seq_by_sid, hits_by_query[(sid, fident, bits)]).
    """
    if not query_pairs:
        return {}, {}
    mmseqs_bin = str(cfg["mmseqs_bin"])
    db_path = cfg["msa_dbs"][db_key]
    gpu_ids = [str(g) for g in (gpus if gpus else ["0", "1", "2", "3"])]
    n_gpus = len(gpu_ids)
    threads_per_worker = str(max(4, cpus // max(1, n_gpus)))

    shards: list[list[tuple[str, str]]] = [[] for _ in range(n_gpus)]
    for idx, pair in enumerate(query_pairs):
        shards[idx % n_gpus].append(pair)

    seq_by_sid: dict[str, str] = {}
    hits_by_query: dict[str, list[tuple[str, float, float]]] = {}

    t_all = time.monotonic()
    print(f"[v3-mmseqs] Sharding {len(query_pairs)} queries across {n_gpus} GPUs vs {db_key}...", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"v3_{db_key}_", dir=str(work_dir)) as tmp_root:
        tmp_path = Path(tmp_root)

        def _run_shard(s_idx: int, gpu_id: str, pairs: list[tuple[str, str]]):
            if not pairs:
                return {}, {}
            t0 = time.monotonic()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            wdir = tmp_path / f"shard_{s_idx}"
            wdir.mkdir(parents=True, exist_ok=True)
            q_faa = wdir / "q.faa"
            _write_fasta(pairs, q_faa)
            qdb = wdir / "qDB"
            res_db = wdir / "resDB"
            tsv_out = wdir / "hits.tsv"
            tmp_sub = wdir / "tmp"
            subprocess.run([mmseqs_bin, "createdb", str(q_faa), str(qdb)], check=True, env=env)
            cmd = [
                mmseqs_bin, "search", str(qdb), str(db_path), str(res_db), str(tmp_sub),
                "--threads", threads_per_worker,
                "--num-iterations", "1",
                "--max-seqs", str(max_seqs),
                "-e", "1e-3",
                "-a",
                "--gpu", "1",
            ]
            if min_seq_id > 0:
                cmd.extend(["--min-seq-id", str(min_seq_id)])
            subprocess.run(cmd, check=True, env=env)
            subprocess.run(
                [
                    mmseqs_bin, "convertalis", str(qdb), str(db_path), str(res_db), str(tsv_out),
                    "--format-output", "query,target,fident,evalue,bits,tlen,tseq",
                    "--threads", threads_per_worker,
                ],
                check=True,
                env=env,
            )
            loc_seqs: dict[str, str] = {}
            loc_hits: dict[str, list[tuple[str, float, float]]] = {}
            if tsv_out.is_file():
                with open(tsv_out, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 7:
                            continue
                        qn, tn = parts[0], parts[1]
                        fident = float(parts[2])
                        bits = float(parts[4])
                        tseq = re.sub(r"[^A-Za-z]", "", parts[6]).upper()
                        if 35 <= len(tseq) <= max_len:
                            sid = f"{db_key}|{tn}"
                            loc_seqs[sid] = tseq
                            loc_hits.setdefault(qn, []).append((sid, fident, bits))
            shutil.rmtree(wdir, ignore_errors=True)
            print(
                f"[v3-mmseqs]   [GPU {gpu_id}] {db_key} shard {s_idx}: {len(loc_seqs)} seqs in {time.monotonic() - t0:.1f}s",
                flush=True,
            )
            return loc_seqs, loc_hits

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
            futs = [ex.submit(_run_shard, idx, gpu_ids[idx], shards[idx]) for idx in range(n_gpus) if shards[idx]]
            for fut in concurrent.futures.as_completed(futs):
                ls, lh = fut.result()
                seq_by_sid.update(ls)
                for qn, hlist in lh.items():
                    hits_by_query.setdefault(qn, []).extend(hlist)

    print(f"[v3-mmseqs] {db_key} total: {len(seq_by_sid)} seqs in {time.monotonic() - t_all:.1f}s", flush=True)
    return seq_by_sid, hits_by_query


def _harvest_hmms_zero_gpu_and_afdb(
    hmm_records: list[dict],
    out_struct_dir: Path,
    work_dir: Path,
    cfg: dict,
    *,
    tag: str,
    activity: str,
    gpus: list[str] | None = None,
    cpus: int = 24,
    min_plddt: float = 70.0,
    min_cov: float = 0.65,
) -> tuple[list[dict], list[dict]]:
    """Harvest HMM structures from Swiss-Prot AFDB v6 -> RCSB PDB -> EBI AFDB (4-GPU uniprot_pad).

    Returns (harvested_manifest_rows, fold_queue_rows) where fold_queue_rows have sequences ready
    for 4-GPU ESMFold2 (with <=750 aa domain splitting if >1,000 aa).
    """
    import pyhmmer

    out_struct_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    hmm_by_name = {r["hmm_name"]: r for r in hmm_records}
    harvested: list[dict] = []
    covered: set[str] = set()

    if not hmm_records:
        return [], []

    # 1. Local Swiss-Prot AFDB v6
    sp_hits = _run_pyhmmer_top_candidates(hmm_records, SWISSPROT_FASTA, cpus=cpus, min_cov=min_cov, top_k=20)
    sp_n = 0
    for hname, cands in sorted(sp_hits.items()):
        rec = hmm_by_name[hname]
        for c in cands:
            parts = c["target_name"].split("|")
            acc = parts[1] if len(parts) >= 2 else c["target_name"]
            gz = SWISSPROT_AFDB_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"
            if not gz.is_file():
                continue
            try:
                pdb_txt = gzip.decompress(gz.read_bytes()).decode("utf-8", errors="replace")
            except Exception:
                continue
            plddt, n_ca = _pdb_ca_plddt(pdb_txt)
            if plddt < min_plddt or n_ca < 30:
                continue
            dst = out_struct_dir / f"{_safe_id(hname)}__AF_{acc}.pdb"
            dst.write_text(pdb_txt, encoding="utf-8")
            harvested.append({
                "hmm_name": hname, "system": rec["system"], "subsystem": rec["subsystem"],
                "gene_name": rec.get("gene_name", hname), "source": f"{tag}_SwissProt_AFDBv6",
                "activity": activity, "accession": acc, "plddt": round(plddt, 2),
                "file_path": str(dst),
            })
            covered.add(hname)
            sp_n += 1
            break
    print(f"[{tag}] Swiss-Prot AFDB v6 harvested: {sp_n}/{len(hmm_records)}", flush=True)

    # 2. Local RCSB PDB single-chain mmCIFs
    rem_pdb = [r for r in hmm_records if r["hmm_name"] not in covered]
    pdb_hits = _run_pyhmmer_top_candidates(rem_pdb, PDB_SEQRES_FASTA, cpus=cpus, min_cov=min_cov, top_k=20)
    pdb_n = 0
    for hname, cands in sorted(pdb_hits.items()):
        rec = hmm_by_name[hname]
        for c in cands:
            tname = c["target_name"]
            if "_" not in tname:
                continue
            pdb_id, chain_id = tname.split("_", 1)
            cif_p = PDB_MMCIF_DIR / f"{pdb_id.lower()}.cif"
            if not cif_p.is_file():
                continue
            dst = out_struct_dir / f"{_safe_id(hname)}__PDB_{pdb_id.lower()}_{chain_id}.cif"
            n_ca = extract_single_chain_mmcif(cif_p, chain_id, dst, f"{hname}_{pdb_id}_{chain_id}")
            if n_ca < 30:
                dst.unlink(missing_ok=True)
                continue
            harvested.append({
                "hmm_name": hname, "system": rec["system"], "subsystem": rec["subsystem"],
                "gene_name": rec.get("gene_name", hname), "source": f"{tag}_RCSB_PDB",
                "activity": activity, "accession": f"{pdb_id.lower()}_{chain_id}", "plddt": 100.0,
                "file_path": str(dst),
            })
            covered.add(hname)
            pdb_n += 1
            break
    print(f"[{tag}] RCSB PDB single-chain harvested: {pdb_n}/{len(rem_pdb)}", flush=True)

    # 3. 4-GPU uniprot_pad -> pyhmmer validate -> EBI AlphaFold DB API (up to 2,700 aa!)
    rem_up = [r for r in hmm_records if r["hmm_name"] not in covered]
    q_pairs: list[tuple[str, str]] = []
    for rec in rem_up:
        with pyhmmer.plan7.HMMFile(rec["hmm_path"]) as hf:
            hmm = hf.read()
        if hmm is None or not hmm.consensus:
            continue
        seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "A", hmm.consensus.upper())
        if len(seq) >= 25:
            q_pairs.append((rec["hmm_name"], seq))

    up_seqs, _ = _sharded_mmseqs_uniprot(q_pairs, cfg, work_dir, db_key="uniprot", gpus=gpus, cpus=cpus, max_seqs=25)
    up_hits: dict[str, list[dict]] = {}
    if up_seqs:
        up_faa = work_dir / f"{tag}_uniprot_cands.faa"
        _write_fasta(list(up_seqs.items()), up_faa)
        up_hits = _run_pyhmmer_top_candidates(rem_up, up_faa, cpus=cpus, min_cov=min_cov, top_k=20)

    def _fetch_one(hname: str, cands: list[dict]) -> dict | None:
        rec = hmm_by_name[hname]
        tried: set[str] = set()
        for c in cands:
            acc = _extract_uniprot_acc(c["target_name"])
            if not acc or acc in tried:
                continue
            tried.add(acc)
            ok, info = _fetch_ebi_afdb_one(acc, out_struct_dir, hname, min_plddt=min_plddt)
            if ok:
                return {
                    "hmm_name": hname, "system": rec["system"], "subsystem": rec["subsystem"],
                    "gene_name": rec.get("gene_name", hname), "source": f"{tag}_EBI_AFDB",
                    "activity": activity, "accession": info["acc"], "plddt": info["plddt"],
                    "file_path": info["file_path"],
                }
            if len(tried) >= 6:
                break
        return None

    ebi_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_fetch_one, h, cs): h for h, cs in sorted(up_hits.items())}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                harvested.append(res)
                covered.add(res["hmm_name"])
                ebi_n += 1
    print(f"[{tag}] EBI AlphaFold DB harvested: {ebi_n}/{len(rem_up)}", flush=True)

    # 4. Remaining uncovered -> also check bfd_pad for any metagenomic-only HMMs, then queue for 4-GPU ESMFold2
    rem_fold_hmms = [r for r in hmm_records if r["hmm_name"] not in covered]
    need_bfd = [r for r in rem_fold_hmms if r["hmm_name"] not in up_hits]
    bfd_seqs: dict[str, str] = {}
    bfd_hits: dict[str, list[dict]] = {}
    if need_bfd:
        bq: list[tuple[str, str]] = []
        for rec in need_bfd:
            with pyhmmer.plan7.HMMFile(rec["hmm_path"]) as hf:
                hmm = hf.read()
            if hmm is None or not hmm.consensus:
                continue
            seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "A", hmm.consensus.upper())
            if len(seq) >= 25:
                bq.append((rec["hmm_name"], seq))
        bfd_seqs, _ = _sharded_mmseqs_uniprot(bq, cfg, work_dir, db_key="bfd", gpus=gpus, cpus=cpus, max_seqs=25, max_len=2000)
        if bfd_seqs:
            bfd_faa = work_dir / f"{tag}_bfd_cands.faa"
            _write_fasta(list(bfd_seqs.items()), bfd_faa)
            bfd_hits = _run_pyhmmer_top_candidates(need_bfd, bfd_faa, cpus=cpus, min_cov=min_cov, top_k=15)

    fold_queue: list[dict] = []
    for rec in rem_fold_hmms:
        h = rec["hmm_name"]
        cands = up_hits.get(h) or bfd_hits.get(h) or []
        seq_map = up_seqs if h in up_hits else bfd_seqs
        if not cands:
            continue
        pref = [c for c in cands if 35 <= c["target_len"] <= 1000]
        best = max(pref, key=lambda x: x["score"]) if pref else max(cands, key=lambda x: x["score"])
        seq = seq_map.get(best["target_name"], "")
        if not seq:
            continue
        if len(seq) <= 1000:
            fold_queue.append({
                "rep_id": _safe_id(f"{tag}__{h}"),
                "layer_tag": tag,
                "hmm_name": h,
                "system": rec["system"],
                "subsystem": rec["subsystem"],
                "gene_name": rec.get("gene_name", h),
                "activity": activity,
                "accession": best["target_name"],
                "sequence": seq,
            })
        else:
            win = 750
            step = max(450, (len(seq) - win) // max(1, (len(seq) - 1) // 650))
            starts = list(range(0, max(1, len(seq) - win + 1), step))
            if starts[-1] + win < len(seq):
                starts.append(len(seq) - win)
            for idx, st in enumerate(starts[:3], start=1):
                fold_queue.append({
                    "rep_id": _safe_id(f"{tag}__{h}__dom{idx}"),
                    "layer_tag": tag,
                    "hmm_name": h,
                    "system": rec["system"],
                    "subsystem": rec["subsystem"],
                    "gene_name": rec.get("gene_name", h),
                    "activity": activity,
                    "accession": f"{best['target_name']}_dom{idx}",
                    "sequence": seq[st : st + win],
                })

    print(
        f"[{tag}] Total harvested: {len(harvested)}/{len(hmm_records)}; "
        f"queued for 4-GPU ESMFold2: {len(fold_queue)} seqs ({len({r['hmm_name'] for r in fold_queue})} HMMs)",
        flush=True,
    )
    return harvested, fold_queue


def _collect_padloc_unique_hmms(padloc_dir: Path, current_db_faa: Path, cpus: int = 24) -> list[dict]:
    """Identify PADLOC v2 unique (system, protein_name) HMMs NOT already represented in current DefenseStructDB."""
    import pyhmmer

    hmm_meta_path = padloc_dir / "hmm_meta.txt"
    sys_meta_path = padloc_dir / "sys_meta.txt"
    hmm_dir = padloc_dir / "hmm"
    sys_dir = padloc_dir / "sys"

    sys_meta = pd.read_csv(sys_meta_path, sep="\t", dtype=str).fillna("")
    active_yamls = set(sys_meta.loc[sys_meta["search"] == "TRUE", "yaml.name"])
    sys_by_yaml = {r["yaml.name"]: r["system"] for _, r in sys_meta.iterrows()}

    prot_to_sys: dict[str, tuple[str, str]] = {}
    for yml in sorted(sys_dir.glob("*.yaml")):
        if yml.stem not in active_yamls:
            continue
        sys_label = sys_by_yaml.get(yml.stem, yml.stem)
        txt = yml.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"^\s*-\s*([A-Za-z0-9_.-]+)\s*$", txt, re.M):
            pn = m.group(1)
            if pn not in prot_to_sys:
                prot_to_sys[pn] = (sys_label, yml.stem)

    all_padloc: list[dict] = []
    hm = pd.read_csv(hmm_meta_path, sep="\t", dtype=str).fillna("")
    for _, r in hm.iterrows():
        acc = r.get("hmm.accession", "").strip()
        hpath = hmm_dir / f"{acc}.hmm"
        if not acc or not hpath.is_file():
            continue
        pnames = [x.strip() for x in r.get("protein.name", "").split("|") if x.strip()]
        matched = None
        for pn in pnames:
            if pn in prot_to_sys:
                matched = (pn, prot_to_sys[pn][0], prot_to_sys[pn][1])
                break
        if not matched:
            continue
        pname, sys_label, sub_label = matched
        # Skip prohibited/generic helper tags if present
        if sys_label.lower() in ("other", ""):
            continue
        all_padloc.append({
            "hmm_name": acc,
            "protein_name": pname,
            "system": _safe_id(sys_label),
            "subsystem": sub_label,
            "gene_name": f"PADLOC__{_safe_id(pname)}__{acc}",
            "hmm_path": str(hpath),
        })

    # Fast biological deduplication vs current_db_v21.faa (~11s)
    hits_existing = _run_pyhmmer_top_candidates(all_padloc, current_db_faa, cpus=cpus, evalue=1e-5, min_cov=0.55, top_k=1)

    # Pick 1 best (longest-profile) uncovered HMM per unique (system, protein_name)
    by_key: dict[tuple[str, str], list[dict]] = {}
    for rec in all_padloc:
        if rec["hmm_name"] in hits_existing:
            continue
        by_key.setdefault((rec["system"], rec["protein_name"]), []).append(rec)

    unique_reps: list[dict] = []
    for (_sys, _pn), recs in sorted(by_key.items()):
        best_rec = recs[0]
        if len(recs) > 1:
            best_len = -1
            for r in recs:
                with pyhmmer.plan7.HMMFile(r["hmm_path"]) as hf:
                    h = hf.read()
                mlen = int(h.M) if h is not None else 0
                if mlen > best_len:
                    best_len = mlen
                    best_rec = r
        unique_reps.append(best_rec)

    print(
        f"[v3-padloc] Active PADLOC HMMs={len(all_padloc)}, covered by v2.1 DB={len(hits_existing)}, "
        f"unique uncovered (system, protein_name) reps={len(unique_reps)}",
        flush=True,
    )
    return unique_reps


def harvest_v3_multirep_swissprot(
    db_dir: Path,
    current_db_faa: Path,
    cfg: dict,
    *,
    cpus: int = 24,
    min_plddt: float = 75.0,
    max_new_per_hmm: int = 2,
    max_seq_id: float = 0.35,
) -> list[dict]:
    """Layer 5 (0 GPU): Add up to 2 <35%-identity Swiss-Prot AFDB v6 structural sub-family reps per Defense+Cas HMM."""
    db_dir = Path(db_dir).resolve()
    out_dir = db_dir / "v3_multirep_swissprot"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = db_dir / "v3_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    df_map = _parse_df_definitions(DF_MODELS_DIR)
    cas_map = _parse_cas_definitions(CAS_MODELS_DIR)
    all_hmms: list[dict] = []
    for p in sorted((DF_MODELS_DIR / "profiles").glob("*.hmm")):
        name = p.stem
        act, sys_n, sub_n = df_map.get(name, ("Defense", name.split("__")[0], name.split("__")[0]))
        if act != "Defense":
            continue
        all_hmms.append({"hmm_name": name, "system": sys_n, "subsystem": sub_n, "hmm_path": str(p)})
    for p in sorted((CAS_MODELS_DIR / "profiles").glob("*.hmm")):
        name = p.stem
        _act, sys_n, sub_n = cas_map.get(name, ("Defense", "Cas", "CAS_Other"))
        all_hmms.append({"hmm_name": name, "system": sys_n, "subsystem": sub_n, "hmm_path": str(p)})

    sp_hits = _run_pyhmmer_top_candidates(all_hmms, SWISSPROT_FASTA, cpus=cpus, evalue=1e-5, min_cov=0.65, top_k=30)
    hmm_by_name = {r["hmm_name"]: r for r in all_hmms}

    # Collect unique Swiss-Prot candidate accessions that have AFDB v6 PDBs on disk
    wanted_sp_names: set[str] = set()
    for cands in sp_hits.values():
        for c in cands:
            parts = c["target_name"].split("|")
            acc = parts[1] if len(parts) >= 2 else c["target_name"]
            if (SWISSPROT_AFDB_DIR / f"AF-{acc}-F1-model_v6.pdb.gz").is_file():
                wanted_sp_names.add(c["target_name"])

    # Stream Swiss-Prot FASTA once to grab sequences of candidate hits
    sp_seqs: dict[str, str] = {}
    cur_id: str | None = None
    buf: list[str] = []
    with open(SWISSPROT_FASTA, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_id is not None:
                    sp_seqs[cur_id] = "".join(buf).strip().upper()
                hdr = line[1:].strip().split()[0]
                cur_id = hdr if hdr in wanted_sp_names else None
                buf = []
            elif cur_id is not None:
                buf.append(line.strip())
    if cur_id is not None:
        sp_seqs[cur_id] = "".join(buf).strip().upper()

    # Check sequence identity of all candidate Swiss-Prot seqs vs current_db.faa using mmseqs easy-search (CPU, ~2s)
    mmseqs_bin = str(cfg["mmseqs_bin"])
    cand_faa = work_dir / "multirep_sp_cands.faa"
    _write_fasta(list(sp_seqs.items()), cand_faa)
    aln_tsv = work_dir / "multirep_vs_cur.tsv"
    with tempfile.TemporaryDirectory(prefix="v3_mr_", dir=str(work_dir)) as tmpd:
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(cand_faa), str(current_db_faa), str(aln_tsv), tmpd,
                "--min-seq-id", str(max_seq_id), "-c", "0.5", "--cov-mode", "2",
                "--threads", str(cpus), "-v", "1",
            ],
            check=True,
        )
    too_close: set[str] = set()
    if aln_tsv.is_file():
        for line in aln_tsv.read_text(encoding="utf-8").splitlines():
            if line:
                too_close.add(line.split("\t")[0])

    # Cluster remaining diverse Swiss-Prot candidates at 35% identity so added reps are mutually non-redundant
    div_items = [(sid, seq) for sid, seq in sp_seqs.items() if sid not in too_close and 40 <= len(seq) <= 2700]
    div_faa = work_dir / "multirep_div.faa"
    _write_fasta(div_items, div_faa)
    rep_set: set[str] = set()
    if div_items:
        clu_prefix = work_dir / "multirep_clu"
        with tempfile.TemporaryDirectory(prefix="v3_mr_clu_", dir=str(work_dir)) as tmpd:
            subprocess.run(
                [
                    mmseqs_bin, "easy-cluster", str(div_faa), str(clu_prefix), tmpd,
                    "--min-seq-id", str(max_seq_id), "-c", "0.7", "--threads", str(cpus), "-v", "1",
                ],
                check=True,
            )
        rep_faa = Path(f"{clu_prefix}_rep_seq.fasta")
        if rep_faa.is_file():
            rep_set = set(_read_fasta_dict(rep_faa).keys())

    # Register up to max_new_per_hmm high-pLDDT diverse representatives per HMM
    used_acc: set[str] = set()
    rows: list[dict] = []
    for hname, cands in sorted(sp_hits.items()):
        rec = hmm_by_name[hname]
        added = 0
        for c in cands:
            tname = c["target_name"]
            if tname not in rep_set:
                continue
            parts = tname.split("|")
            acc = parts[1] if len(parts) >= 2 else tname
            if acc in used_acc:
                continue
            gz = SWISSPROT_AFDB_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"
            if not gz.is_file():
                continue
            try:
                pdb_txt = gzip.decompress(gz.read_bytes()).decode("utf-8", errors="replace")
            except Exception:
                continue
            plddt, n_ca = _pdb_ca_plddt(pdb_txt)
            if plddt < min_plddt or n_ca < 40:
                continue
            dst = out_dir / f"{_safe_id(hname)}__MR_{acc}.pdb"
            dst.write_text(pdb_txt, encoding="utf-8")
            rows.append({
                "hmm_name": hname,
                "system": rec["system"],
                "subsystem": rec["subsystem"],
                "gene_name": hname,
                "source": "MultiRep_SwissProt_AFDBv6",
                "activity": "Defense",
                "accession": acc,
                "plddt": round(plddt, 2),
                "file_path": str(dst),
            })
            used_acc.add(acc)
            added += 1
            if added >= max_new_per_hmm:
                break

    pd.DataFrame(rows).to_csv(db_dir / "v3_multirep_manifest.tsv", sep="\t", index=False)
    print(
        f"[v3-layer5-multirep] Added {len(rows)} <35%-id diverse Swiss-Prot AFDB v6 structures "
        f"across {len({r['hmm_name'] for r in rows})} HMMs (0 GPU)",
        flush=True,
    )
    return rows


def harvest_v3_tadb3(
    db_dir: Path,
    current_db_faa: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    cpus: int = 24,
    min_plddt: float = 70.0,
) -> tuple[list[dict], list[dict]]:
    """Layer 6: Harvest TADB 3.0 experimentally validated Type I-VII TA proteins."""
    db_dir = Path(db_dir).resolve()
    tadb_dir = db_dir / "v3_sources" / "tadb3"
    out_dir = db_dir / "v3_tadb3_structs"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = db_dir / "v3_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    raw_recs: dict[str, dict] = {}
    for fas in sorted(tadb_dir.glob("type_*_exp.fas")):
        # filename like type_II_T_exp.fas -> ta_type=Type_II, role=Toxin/Antitoxin
        parts = fas.stem.split("_")
        ta_type = f"TADB3_Type_{parts[1]}" if len(parts) >= 3 else "TADB3"
        role = "Toxin" if (len(parts) >= 3 and parts[2] == "T") else "Antitoxin"
        cur_h: str | None = None
        buf: list[str] = []
        entries: list[tuple[str, str]] = []
        for line in fas.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(">"):
                if cur_h is not None:
                    entries.append((cur_h, "".join(buf).upper().replace("*", "")))
                cur_h = line[1:].strip()
                buf = []
            elif cur_h is not None:
                buf.append(line.strip())
        if cur_h is not None:
            entries.append((cur_h, "".join(buf).upper().replace("*", "")))

        for hdr, seq in entries:
            if len(seq) < 35 or set(seq).issubset(set("ACGTUN")):
                continue
            toks = hdr.split()
            tid = _safe_id(f"{ta_type}_{role}_{toks[0]}")
            acc = toks[1] if len(toks) >= 2 else toks[0]
            raw_recs[tid] = {
                "tid": tid, "ta_type": ta_type, "role": role, "acc": acc, "sequence": seq,
            }

    # 1. Cluster TADB 3.0 at 50% identity to remove near-duplicates
    mmseqs_bin = str(cfg["mmseqs_bin"])
    raw_faa = work_dir / "tadb3_raw.faa"
    _write_fasta([(k, v["sequence"]) for k, v in raw_recs.items()], raw_faa)
    clu_prefix = work_dir / "tadb3_clu50"
    with tempfile.TemporaryDirectory(prefix="v3_tadb_clu_", dir=str(work_dir)) as tmpd:
        subprocess.run(
            [
                mmseqs_bin, "easy-cluster", str(raw_faa), str(clu_prefix), tmpd,
                "--min-seq-id", "0.5", "-c", "0.8", "--threads", str(cpus), "-v", "1",
            ],
            check=True,
        )
    nr_seqs = _read_fasta_dict(Path(f"{clu_prefix}_rep_seq.fasta"))

    # 2. Exclude TADB 3.0 reps already covered at >=60% id by existing defense_db (NetFlax/Wiki)
    nr_faa = work_dir / "tadb3_nr50.faa"
    _write_fasta(list(nr_seqs.items()), nr_faa)
    aln_cur = work_dir / "tadb3_vs_cur.tsv"
    with tempfile.TemporaryDirectory(prefix="v3_tadb_dedup_", dir=str(work_dir)) as tmpd:
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(nr_faa), str(current_db_faa), str(aln_cur), tmpd,
                "--min-seq-id", "0.6", "-c", "0.7", "--threads", str(cpus), "-v", "1",
            ],
            check=True,
        )
    already_in_db: set[str] = set()
    if aln_cur.is_file():
        for line in aln_cur.read_text(encoding="utf-8").splitlines():
            if line:
                already_in_db.add(line.split("\t")[0])

    unique_tids = [tid for tid in sorted(nr_seqs.keys()) if tid not in already_in_db]
    print(
        f"[v3-layer6-tadb3] Raw proteins={len(raw_recs)}, nr50={len(nr_seqs)}, "
        f"already in v2.1 DB={len(already_in_db)}, unique new TADB3 reps={len(unique_tids)}",
        flush=True,
    )

    harvested: list[dict] = []
    covered: set[str] = set()

    # 3. Search local Swiss-Prot (>=80% id) -> local Swiss-Prot AFDB v6 PDBs
    if unique_tids:
        u_faa = work_dir / "tadb3_unique.faa"
        _write_fasta([(tid, nr_seqs[tid]) for tid in unique_tids], u_faa)
        sp_aln = work_dir / "tadb3_vs_sp.tsv"
        with tempfile.TemporaryDirectory(prefix="v3_tadb_sp_", dir=str(work_dir)) as tmpd:
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(u_faa), str(SWISSPROT_FASTA), str(sp_aln), tmpd,
                    "--min-seq-id", "0.8", "-c", "0.75", "--threads", str(cpus), "-v", "1",
                ],
                check=True,
            )
        sp_best: dict[str, list[str]] = {}
        if sp_aln.is_file():
            for line in sp_aln.read_text(encoding="utf-8").splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    sp_best.setdefault(parts[0], []).append(parts[1])
        for tid, targets in sp_best.items():
            meta = raw_recs[tid]
            for t in targets:
                tp = t.split("|")
                acc = tp[1] if len(tp) >= 2 else t
                gz = SWISSPROT_AFDB_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"
                if not gz.is_file():
                    continue
                try:
                    pdb_txt = gzip.decompress(gz.read_bytes()).decode("utf-8", errors="replace")
                except Exception:
                    continue
                plddt, n_ca = _pdb_ca_plddt(pdb_txt)
                if plddt < min_plddt or n_ca < 30:
                    continue
                dst = out_dir / f"{tid}__AF_{acc}.pdb"
                dst.write_text(pdb_txt, encoding="utf-8")
                harvested.append({
                    "hmm_name": tid,
                    "system": "TADB3_TA",
                    "subsystem": meta["ta_type"],
                    "gene_name": f"{meta['ta_type']}__{meta['role']}_{meta['acc']}",
                    "source": "TADB3_SwissProt_AFDBv6",
                    "activity": "Defense",
                    "accession": acc,
                    "plddt": round(plddt, 2),
                    "file_path": str(dst),
                })
                covered.add(tid)
                break
        print(f"[v3-layer6-tadb3] Swiss-Prot AFDB v6 harvested: {len(covered)}/{len(unique_tids)}", flush=True)

    # 4. Search remaining unique TADB3 reps on 4 GPUs vs uniprot_pad (>=80% id) -> EBI AFDB
    rem_tids = [tid for tid in unique_tids if tid not in covered]
    if rem_tids:
        _, up_hits = _sharded_mmseqs_uniprot(
            [(tid, nr_seqs[tid]) for tid in rem_tids],
            cfg, work_dir, db_key="uniprot", gpus=gpus, cpus=cpus, max_seqs=10, min_seq_id=0.8,
        )

        def _fetch_tadb(tid: str, hlist: list[tuple[str, float, float]]) -> dict | None:
            meta = raw_recs[tid]
            tried: set[str] = set()
            for sid, _fid, _bits in sorted(hlist, key=lambda x: -x[2]):
                acc = _extract_uniprot_acc(sid)
                if not acc or acc in tried:
                    continue
                tried.add(acc)
                ok, info = _fetch_ebi_afdb_one(acc, out_dir, tid, min_plddt=min_plddt)
                if ok:
                    return {
                        "hmm_name": tid,
                        "system": "TADB3_TA",
                        "subsystem": meta["ta_type"],
                        "gene_name": f"{meta['ta_type']}__{meta['role']}_{meta['acc']}",
                        "source": "TADB3_EBI_AFDB",
                        "activity": "Defense",
                        "accession": info["acc"],
                        "plddt": info["plddt"],
                        "file_path": info["file_path"],
                    }
                if len(tried) >= 5:
                    break
            return None

        ebi_n = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(_fetch_tadb, tid, hl): tid for tid, hl in up_hits.items()}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is not None:
                    harvested.append(res)
                    covered.add(res["hmm_name"])
                    ebi_n += 1
        print(f"[v3-layer6-tadb3] EBI AFDB harvested: {ebi_n}/{len(rem_tids)}", flush=True)

    # 5. Any still-uncovered unique TADB 3.0 reps -> queue directly for 4-GPU ESMFold2
    fold_queue: list[dict] = []
    for tid in unique_tids:
        if tid in covered:
            continue
        meta = raw_recs[tid]
        seq = nr_seqs[tid]
        if len(seq) > 1000:
            seq = seq[:1000]
        fold_queue.append({
            "rep_id": _safe_id(f"TADB3__{tid}"),
            "layer_tag": "TADB3",
            "hmm_name": tid,
            "system": "TADB3_TA",
            "subsystem": meta["ta_type"],
            "gene_name": f"{meta['ta_type']}__{meta['role']}_{meta['acc']}",
            "activity": "Defense",
            "accession": meta["acc"],
            "sequence": seq,
        })
    print(f"[v3-layer6-tadb3] Queued for 4-GPU ESMFold2: {len(fold_queue)}", flush=True)
    return harvested, fold_queue


def run_v3_harvest_all(
    db_dir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    cpus: int = 24,
) -> dict:
    """Run all v3 zero-GPU + AFDB harvests (Layers 4, 5, 6, 7) and build unified 4-GPU fold queue."""
    db_dir = Path(db_dir).resolve()
    work_dir = db_dir / "v3_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    foldseek_bin = str(cfg["foldseek_bin"])
    gpu_ids = [str(g) for g in (gpus if gpus else ["0", "1", "2", "3"])]

    # 0. Export current defense_db sequences to FASTA (~0.1s)
    cur_faa = work_dir / "current_db_v21.faa"
    subprocess.run([foldseek_bin, "convert2fasta", str(db_dir / "defense_db"), str(cur_faa)], check=True)

    # 1. Layer 7A: PHOLD AcrDB sub-DB (0.2s, 0 GPU)
    acr_sum = extract_phold_acr_subdb(db_dir, foldseek_bin=foldseek_bin, min_plddt=75.0)
    acr_faa = work_dir / "acr_subdb.faa"
    subprocess.run([foldseek_bin, "convert2fasta", str(db_dir / "acr_subdb" / "acr_db"), str(acr_faa)], check=True)

    # 2. Layer 5: Multi-Rep Swiss-Prot AFDB v6 structural diversity (0 GPU)
    mr_rows = harvest_v3_multirep_swissprot(db_dir, cur_faa, cfg, cpus=cpus, min_plddt=75.0)

    # 3. Layer 4: PADLOC v2 unique HMMs (Defense)
    padloc_dir = db_dir / "v3_sources" / "padloc_db"
    padloc_hmms = _collect_padloc_unique_hmms(padloc_dir, cur_faa, cpus=cpus)
    padloc_harv, padloc_q = _harvest_hmms_zero_gpu_and_afdb(
        padloc_hmms, db_dir / "v3_padloc_structs", work_dir, cfg,
        tag="PADLOC", activity="Defense", gpus=gpu_ids, cpus=cpus,
    )
    pd.DataFrame(padloc_harv).to_csv(db_dir / "v3_padloc_harvest_manifest.tsv", sep="\t", index=False)

    # 4. Layer 6: TADB 3.0 experimental TA (Defense)
    tadb_harv, tadb_q = harvest_v3_tadb3(db_dir, cur_faa, cfg, gpus=gpu_ids, cpus=cpus)
    pd.DataFrame(tadb_harv).to_csv(db_dir / "v3_tadb3_harvest_manifest.tsv", sep="\t", index=False)

    # 5. Layer 7B: DefenseFinder 178 Antidefense (ADF) HMMs (Antidefense)
    df_map = _parse_df_definitions(DF_MODELS_DIR)
    adf_all: list[dict] = []
    for p in sorted((DF_MODELS_DIR / "profiles").glob("*.hmm")):
        name = p.stem
        act, sys_n, sub_n = df_map.get(name, ("Defense", "", ""))
        if act != "Antidefense":
            continue
        adf_all.append({
            "hmm_name": name, "system": sys_n, "subsystem": sub_n,
            "gene_name": name, "hmm_path": str(p),
        })
    # Skip ADF HMMs already strongly covered by PHOLD AcrDB sub-DB
    acr_covered = _run_pyhmmer_top_candidates(adf_all, acr_faa, cpus=cpus, evalue=1e-10, min_cov=0.70, top_k=1)
    adf_unique = [r for r in adf_all if r["hmm_name"] not in acr_covered]
    print(
        f"[v3-layer7b-adf] Total DF ADF HMMs={len(adf_all)}, already covered by PHOLD AcrDB={len(acr_covered)}, "
        f"remaining unique ADF HMMs={len(adf_unique)}",
        flush=True,
    )
    adf_harv, adf_q = _harvest_hmms_zero_gpu_and_afdb(
        adf_unique, db_dir / "v3_adf_structs", work_dir, cfg,
        tag="ADF", activity="Antidefense", gpus=gpu_ids, cpus=cpus,
    )
    pd.DataFrame(adf_harv).to_csv(db_dir / "v3_adf_harvest_manifest.tsv", sep="\t", index=False)

    # 6. Combine remaining sequences into ONE unified 4-GPU ESMFold2 fold queue
    all_q = padloc_q + tadb_q + adf_q
    fold_work = db_dir / "v3_fold_work"
    fold_work.mkdir(parents=True, exist_ok=True)
    _write_fasta([(r["rep_id"], r["sequence"]) for r in all_q], fold_work / "v3_queue.faa")
    pd.DataFrame([{k: v for k, v in r.items() if k != "sequence"} for r in all_q]).to_csv(
        fold_work / "v3_queue_manifest.tsv", sep="\t", index=False,
    )

    summary = {
        "layer7a_phold_acr": acr_sum["n_acr_structures"],
        "layer5_multirep_sp": len(mr_rows),
        "layer4_padloc_unique_hmms": len(padloc_hmms),
        "layer4_padloc_harvested": len(padloc_harv),
        "layer4_padloc_queued": len(padloc_q),
        "layer6_tadb3_harvested": len(tadb_harv),
        "layer6_tadb3_queued": len(tadb_q),
        "layer7b_adf_unique_hmms": len(adf_unique),
        "layer7b_adf_harvested": len(adf_harv),
        "layer7b_adf_queued": len(adf_q),
        "total_queued_for_4gpu_fold": len(all_q),
    }
    (work_dir / "v3_harvest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[v3-harvest] SUMMARY: {json.dumps(summary)}", flush=True)
    return summary


def fold_v3_queue_and_finalize_manifests(
    db_dir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    min_plddt: float = 70.0,
) -> dict:
    """Run unified 4-GPU MSA + 4-GPU ESMFold2 on v3_queue.faa and write final v3 layer manifests."""
    from defensehub.structure import run_fold, run_msa

    db_dir = Path(db_dir).resolve()
    fold_work = db_dir / "v3_fold_work"
    q_faa = fold_work / "v3_queue.faa"
    q_man = fold_work / "v3_queue_manifest.tsv"

    by_layer: dict[str, list[dict]] = {"PADLOC": [], "TADB3": [], "ADF": []}
    for tag, hname in (
        ("PADLOC", "v3_padloc_harvest_manifest.tsv"),
        ("TADB3", "v3_tadb3_harvest_manifest.tsv"),
        ("ADF", "v3_adf_harvest_manifest.tsv"),
    ):
        hp = db_dir / hname
        if hp.is_file() and hp.stat().st_size > 10:
            by_layer[tag].extend(pd.read_csv(hp, sep="\t").to_dict("records"))

    folded_counts = {"PADLOC": 0, "TADB3": 0, "ADF": 0}
    if q_man.is_file() and q_man.stat().st_size > 10 and q_faa.is_file() and q_faa.stat().st_size > 10:
        qdf = pd.read_csv(q_man, sep="\t")
        if not qdf.empty:
            (fold_work / "integrated").mkdir(parents=True, exist_ok=True)
            shutil.copy2(q_faa, fold_work / "integrated" / "defense_proteins.faa")

            gpu_list = [str(g) for g in (gpus if gpus else ["0", "1", "2", "3"])]
            fold_cfg = dict(cfg)
            # If > 200 proteins, use fast bfd+uniref90 (2 DBs on GPUs) so MSA finishes in ~15 min instead of 2h;
            # if <= 200 proteins, run all 4 AF3 DBs on 4 GPUs!
            if len(qdf) > 200:
                fold_cfg["msa_dbs"] = {k: cfg["msa_dbs"][k] for k in ("bfd", "uniref90") if k in cfg["msa_dbs"]}

            if not (fold_work / "structure" / "msa.done").is_file():
                run_msa(fold_work, fold_cfg, gpus=gpu_list)
            if not (fold_work / "structure" / "fold.done").is_file():
                run_fold(fold_work, fold_cfg, gpus=gpu_list)

            metrics_df = pd.read_csv(fold_work / "structure" / "fold_metrics.tsv", sep="\t")
            merged = qdf.merge(metrics_df, left_on="rep_id", right_on="gene_id", how="left")
            out_map = {
                "PADLOC": db_dir / "v3_padloc_structs",
                "TADB3": db_dir / "v3_tadb3_structs",
                "ADF": db_dir / "v3_adf_structs",
            }
            for d in out_map.values():
                d.mkdir(parents=True, exist_ok=True)

            for _, row in merged.iterrows():
                if str(row.get("fold_status", "")) != "ok":
                    continue
                plddt = row.get("fold_plddt")
                if pd.isna(plddt) or float(plddt) < min_plddt:
                    continue
                cif_name = Path(str(row.get("cif_file", ""))).name
                src_cif = fold_work / "structure" / "cifs" / cif_name
                if not src_cif.is_file():
                    continue
                tag = str(row["layer_tag"])
                dst = out_map[tag] / f"{row['rep_id']}__ESMFold2.cif"
                shutil.copy2(src_cif, dst)
                by_layer[tag].append({
                    "hmm_name": row["hmm_name"],
                    "system": row["system"],
                    "subsystem": row["subsystem"],
                    "gene_name": row["gene_name"],
                    "source": f"{tag}_ESMFold2",
                    "activity": row["activity"],
                    "accession": row["accession"],
                    "plddt": round(float(plddt), 2),
                    "file_path": str(dst),
                })
                folded_counts[tag] = folded_counts.get(tag, 0) + 1

    pd.DataFrame(by_layer["PADLOC"]).to_csv(db_dir / "v3_padloc_manifest.tsv", sep="\t", index=False)
    pd.DataFrame(by_layer["TADB3"]).to_csv(db_dir / "v3_tadb3_manifest.tsv", sep="\t", index=False)
    pd.DataFrame(by_layer["ADF"]).to_csv(db_dir / "v3_adf_manifest.tsv", sep="\t", index=False)

    summary = {
        "v3_padloc_total": len(by_layer["PADLOC"]),
        "v3_tadb3_total": len(by_layer["TADB3"]),
        "v3_adf_total": len(by_layer["ADF"]),
        "folded_kept_by_layer": folded_counts,
    }
    print(f"[v3-fold] FINALIZED MANIFESTS: {json.dumps(summary)}", flush=True)
    return summary
