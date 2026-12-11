"""Expand DefenseHub's Defense-only Foldseek structural database (DefenseStructDB v2).

Four-layer assembly for prokaryotic anti-phage defense structures:
- Layer 1 (Wiki): 478 official DefenseFinder Wiki validated monomers.
- Layer 2A (Harvest, 0 GPU): pyhmmer search of missing DefenseFinder v3.1.0 + CasFinder HMMs
  against local Swiss-Prot AFDB v6 PDBs (mean pLDDT >= 70) and RCSB PDB single-chain mmCIFs.
- Layer 2B (Fold, 4-GPU): Extract 1 natural full-length representative (prefer <= 1000 aa)
  per still-uncovered HMM from local PADS Arsenal / UniRef90, then run MMseqs2-GPU + ESMFold2.
- Layer 3 (NetFlax TA): Extract top 1 Toxin + 1 Antitoxin per NetFlax node (pLDDT >= 75)
  directly from local PHOLD/NetFlax Foldseek DB (`all_phold_structures`).
"""
from __future__ import annotations

import gzip
import json
import re
import shlex
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import pandas as pd

DF_MODELS_DIR = Path("/home/shuaiyuchen/Strain_atlas1.0/models/defense-finder-models")
CAS_MODELS_DIR = Path("/home/shuaiyuchen/Strain_atlas1.0/models/CasFinder")
SWISSPROT_FASTA = Path("/data1/shared/database/swiss_prot/sequence/uniprot_sprot.fasta")
SWISSPROT_AFDB_DIR = Path("/data1/shared/database/swiss_prot/structure")
PDB_SEQRES_FASTA = Path("/data1/shared/models/alphafold3/databases/pdb_seqres_2022_09_28.fasta")
PDB_MMCIF_DIR = Path("/data1/shared/models/alphafold3/databases/mmcif_files")
PADS_ARSENAL_FASTA = Path("/data1/shared/models/defenseSAGE/pads_arsenal/combined/pads_arsenal_all.faa")
UNIREF90_FASTA_GZ = Path("/data1/shared/reference/uniref90/uniref90.fasta.gz")
NETFLAX_TABLE = Path("/data1/shared/reference/phold_db/netflax_annotation_table.tsv")
PHOLD_STRUCT_DB = Path("/data1/shared/reference/phold_db/all_phold_structures")


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def _parse_df_definitions(df_models_dir: Path) -> dict[str, tuple[str, str, str]]:
    """Map HMM name -> (activity, system, subsystem) from defense-finder-models XMLs."""
    def_root = df_models_dir / "definitions"
    mapping: dict[str, tuple[str, str, str]] = {}
    for xml_path in sorted(def_root.rglob("*.xml")):
        rel = xml_path.relative_to(def_root)
        parts = rel.parts
        if parts[0] == "ADF":
            activity = "Antidefense"
            system = parts[1] if len(parts) >= 3 else xml_path.stem
        elif parts[0] == "RM":
            activity = "Defense"
            system = "RM"
        else:
            activity = "Defense"
            system = parts[1] if len(parts) >= 3 else xml_path.stem
        subsystem = xml_path.stem
        tree = ET.parse(xml_path)
        for g in tree.findall(".//gene"):
            name = g.attrib.get("name")
            if name and name not in mapping:
                mapping[name] = (activity, system, subsystem)
    return mapping


def _parse_cas_definitions(cas_models_dir: Path) -> dict[str, tuple[str, str, str]]:
    """Map CasFinder HMM name -> ('Defense', 'Cas', subsystem)."""
    def_root = cas_models_dir / "definitions"
    mapping: dict[str, tuple[str, str, str]] = {}
    for xml_path in sorted(def_root.rglob("*.xml")):
        subsystem = xml_path.stem
        tree = ET.parse(xml_path)
        for g in tree.findall(".//gene"):
            name = g.attrib.get("name")
            if name and name not in mapping:
                mapping[name] = ("Defense", "Cas", subsystem)
    return mapping


def collect_missing_defense_hmms(
    wiki_metadata_tsv: Path,
    df_models_dir: Path = DF_MODELS_DIR,
    cas_models_dir: Path = CAS_MODELS_DIR,
) -> list[dict]:
    """Return list of Defense + CasFinder HMM dicts not yet covered by Wiki monomers."""
    wiki_genes: set[str] = set()
    if wiki_metadata_tsv.is_file():
        df_meta = pd.read_csv(wiki_metadata_tsv, sep="\t")
        # Only count Wiki layer so reruns are idempotent
        wiki_only = df_meta[df_meta["source"].astype(str).str.startswith("DefenseFinder_Wiki")]
        wiki_genes = set(wiki_only["gene_name"].astype(str).str.lower())

    df_map = _parse_df_definitions(df_models_dir)
    cas_map = _parse_cas_definitions(cas_models_dir)

    missing: list[dict] = []
    for p in sorted((df_models_dir / "profiles").glob("*.hmm")):
        name = p.stem
        activity, system, subsystem = df_map.get(name, ("Defense", name.split("__")[0], name.split("__")[0]))
        if activity != "Defense":
            continue
        if name.lower() in wiki_genes:
            continue
        missing.append({
            "hmm_name": name,
            "system": system,
            "subsystem": subsystem,
            "model_source": "DefenseFinder_v3",
            "hmm_path": str(p),
        })

    for p in sorted((cas_models_dir / "profiles").glob("*.hmm")):
        name = p.stem
        _act, system, subsystem = cas_map.get(name, ("Defense", "Cas", "CAS_Other"))
        if name.lower() in wiki_genes:
            continue
        missing.append({
            "hmm_name": name,
            "system": system,
            "subsystem": subsystem,
            "model_source": "CasFinder_v3",
            "hmm_path": str(p),
        })

    return missing


def _to_str(val) -> str:
    return val.decode("utf-8", errors="replace") if isinstance(val, (bytes, bytearray)) else str(val)


def _load_pyhmmer_hmms(hmm_records: list[dict]) -> list:
    import pyhmmer

    hmms = []
    for rec in hmm_records:
        with pyhmmer.plan7.HMMFile(rec["hmm_path"]) as hf:
            hmm = hf.read()
            if hmm is not None:
                # Ensure HMM name matches file stem cleanly
                hmm.name = rec["hmm_name"]
                hmms.append(hmm)
    return hmms


def _pdb_ca_plddt(pdb_text: str) -> tuple[float, int]:
    """Compute mean B-factor (pLDDT) across CA atoms in a PDB string."""
    vals: list[float] = []
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            alt = line[16:17]
            if alt not in (" ", "A", ""):
                continue
            try:
                vals.append(float(line[60:66]))
            except ValueError:
                pass
    if not vals:
        return 0.0, 0
    return sum(vals) / len(vals), len(vals)


def extract_single_chain_mmcif(src_cif: Path, chain_id: str, dst_cif: Path, entry_id: str) -> int:
    """Extract ONLY ATOM records of a single chain (model 1) from an RCSB mmCIF file.

    Returns the number of CA atoms extracted (0 if chain not found).
    """
    text = src_cif.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    cols: list[str] = []
    atom_lines: list[str] = []
    in_atom_loop = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("loop_"):
            # Look ahead to see if this loop is _atom_site
            j = i + 1
            while j < n and lines[j].strip() == "":
                j += 1
            if j < n and lines[j].startswith("_atom_site."):
                in_atom_loop = True
                i = j
                while i < n and lines[i].startswith("_atom_site."):
                    cols.append(lines[i].strip())
                    i += 1
                while i < n:
                    l = lines[i]
                    if not l or l.startswith("#") or l.startswith("loop_") or l.startswith("_"):
                        break
                    if l.startswith("ATOM ") or l.startswith("ATOM\t"):
                        atom_lines.append(l)
                    i += 1
                break
        i += 1

    if not cols or not atom_lines:
        return 0

    col_idx = {c: idx for idx, c in enumerate(cols)}
    idx_atom = col_idx.get("_atom_site.label_atom_id", -1)
    idx_alt = col_idx.get("_atom_site.label_alt_id", -1)
    idx_auth_chain = col_idx.get("_atom_site.auth_asym_id", -1)
    idx_label_chain = col_idx.get("_atom_site.label_asym_id", -1)
    idx_model = col_idx.get("_atom_site.pdbx_PDB_model_num", -1)

    def _filter_by_chain_col(chain_col: int) -> tuple[list[str], int]:
        if chain_col < 0:
            return [], 0
        kept: list[str] = []
        n_ca = 0
        for l in atom_lines:
            # Fast split works on standard RCSB ATOM rows unless quoted tokens appear
            toks = shlex.split(l) if ("'" in l or '"' in l) else l.split()
            if len(toks) < len(cols):
                continue
            if idx_model >= 0 and toks[idx_model] not in ("1", ".", "?"):
                continue
            if idx_alt >= 0 and toks[idx_alt] not in (".", "?", "A"):
                continue
            if toks[chain_col] != chain_id:
                continue
            kept.append(l)
            if idx_atom >= 0 and toks[idx_atom] == "CA":
                n_ca += 1
        return kept, n_ca

    kept, n_ca = _filter_by_chain_col(idx_auth_chain)
    if n_ca < 30 and idx_label_chain >= 0 and idx_label_chain != idx_auth_chain:
        kept2, n_ca2 = _filter_by_chain_col(idx_label_chain)
        if n_ca2 > n_ca:
            kept, n_ca = kept2, n_ca2

    if n_ca < 30:
        return 0

    dst_cif.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_cif, "w", encoding="utf-8") as fh:
        fh.write(f"data_{_safe_id(entry_id)}\n#\nloop_\n")
        for c in cols:
            fh.write(f"{c}\n")
        for l in kept:
            fh.write(l + "\n")
        fh.write("#\n")
    return n_ca


def _domain_profile_cov(hit, hmm_len: int) -> float:
    """Compute union coverage of the HMM profile by passing domains of a hit."""
    if hmm_len <= 0:
        return 0.0
    covered = [False] * hmm_len
    for dom in hit.domains:
        if dom.i_evalue > 1e-3:
            continue
        s = max(0, dom.alignment.hmm_from - 1)
        e = min(hmm_len, dom.alignment.hmm_to)
        for k in range(s, e):
            covered[k] = True
    return sum(covered) / hmm_len


def _run_pyhmmer_top_candidates(
    hmm_records: list[dict],
    fasta_path: Path,
    *,
    cpus: int = 24,
    evalue: float = 1e-5,
    min_cov: float = 0.65,
    top_k: int = 15,
) -> dict[str, list[dict]]:
    """Run pyhmmer hmmsearch of HMMs against a FASTA (plain or .gz) and return top_k hits per HMM."""
    import pyhmmer

    hmms = _load_pyhmmer_hmms(hmm_records)
    if not hmms:
        return {}
    hmm_lens = {_to_str(h.name): int(h.M) for h in hmms}

    t0 = time.time()
    print(
        f"[expand-db] pyhmmer hmmsearch: {len(hmms)} HMMs vs {fasta_path.name} (cpus={cpus}, E<={evalue})...",
        flush=True,
    )
    results: dict[str, list[dict]] = {}
    with pyhmmer.easel.SequenceFile(str(fasta_path), digital=True) as sf:
        # Read block-by-block for huge files (>500 MB) so memory stays lean
        is_huge = fasta_path.stat().st_size > 400_000_000
        if not is_huge:
            seqs = sf.read_block()
            for top_hits in pyhmmer.hmmer.hmmsearch(hmms, seqs, cpus=cpus, E=evalue):
                qname = _to_str(top_hits.query.name)
                hlen = hmm_lens[qname]
                cands = []
                for hit in top_hits:
                    if not hit.included:
                        continue
                    cov = _domain_profile_cov(hit, hlen)
                    if cov < min_cov:
                        continue
                    cands.append({
                        "target_name": _to_str(hit.name),
                        "score": float(hit.score),
                        "evalue": float(hit.evalue),
                        "profile_cov": round(cov, 4),
                        "target_len": int(hit.length),
                    })
                    if len(cands) >= top_k:
                        break
                if cands:
                    results[qname] = cands
        else:
            # Stream in chunks of 400k sequences
            chunk_idx = 0
            while True:
                seqs = sf.read_block(sequences=400_000)
                if len(seqs) == 0:
                    break
                chunk_idx += 1
                for top_hits in pyhmmer.hmmer.hmmsearch(hmms, seqs, cpus=cpus, E=evalue):
                    qname = _to_str(top_hits.query.name)
                    hlen = hmm_lens[qname]
                    bucket = results.setdefault(qname, [])
                    for hit in top_hits:
                        if not hit.included:
                            continue
                        cov = _domain_profile_cov(hit, hlen)
                        if cov < min_cov:
                            continue
                        bucket.append({
                            "target_name": _to_str(hit.name),
                            "score": float(hit.score),
                            "evalue": float(hit.evalue),
                            "profile_cov": round(cov, 4),
                            "target_len": int(hit.length),
                        })
                    # Keep top_k best-scoring (plus top_k <=1000aa) to cap RAM
                    if len(bucket) > top_k * 3:
                        short = sorted([c for c in bucket if c["target_len"] <= 1000], key=lambda x: -x["score"])[:top_k]
                        all_top = sorted(bucket, key=lambda x: -x["score"])[:top_k]
                        seen = set()
                        merged = []
                        for c in short + all_top:
                            if c["target_name"] not in seen:
                                seen.add(c["target_name"])
                                merged.append(c)
                        results[qname] = merged
                if chunk_idx % 5 == 0:
                    print(
                        f"[expand-db]   streamed {chunk_idx} chunks ({chunk_idx * 400_000:,} seqs), "
                        f"HMMs with hits so far: {len(results)}/{len(hmms)} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
            for qname, bucket in list(results.items()):
                bucket.sort(key=lambda x: -x["score"])

    print(
        f"[expand-db] pyhmmer done in {time.time() - t0:.1f}s: {len(results)}/{len(hmms)} HMMs had passing hits.",
        flush=True,
    )
    return results


def harvest_stage2a(
    db_dir: Path,
    *,
    cpus: int = 24,
    min_plddt: float = 70.0,
    min_cov: float = 0.65,
) -> dict:
    """Stage 2A: Zero-GPU harvest of missing Defense+Cas HMMs from Swiss-Prot AFDB v6 and RCSB PDB."""
    db_dir = Path(db_dir).resolve()
    sp_out = db_dir / "harvested_swissprot"
    pdb_out = db_dir / "harvested_pdb"
    sp_out.mkdir(parents=True, exist_ok=True)
    pdb_out.mkdir(parents=True, exist_ok=True)

    missing = collect_missing_defense_hmms(db_dir / "metadata.tsv")
    hmm_by_name = {r["hmm_name"]: r for r in missing}
    print(f"[stage2a] Total missing Defense+Cas HMMs to cover: {len(missing)}", flush=True)

    harvested_rows: list[dict] = []
    covered_hmms: set[str] = set()

    # 1. Search Swiss-Prot -> AFDB v6 PDBs
    sp_hits = _run_pyhmmer_top_candidates(missing, SWISSPROT_FASTA, cpus=cpus, min_cov=min_cov, top_k=20)
    sp_count = 0
    for hmm_name, cands in sorted(sp_hits.items()):
        rec = hmm_by_name[hmm_name]
        for c in cands:
            # target_name like sp|P12345|GENE_ECOLI
            parts = c["target_name"].split("|")
            acc = parts[1] if len(parts) >= 2 else c["target_name"]
            gz_path = SWISSPROT_AFDB_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"
            if not gz_path.is_file():
                continue
            try:
                pdb_text = gzip.decompress(gz_path.read_bytes()).decode("utf-8", errors="replace")
            except Exception:
                continue
            plddt, n_ca = _pdb_ca_plddt(pdb_text)
            if plddt < min_plddt or n_ca < 30:
                continue
            fname = f"{_safe_id(hmm_name)}__AF_{acc}.pdb"
            dst = sp_out / fname
            dst.write_text(pdb_text, encoding="utf-8")
            harvested_rows.append({
                "hmm_name": hmm_name,
                "system": rec["system"],
                "subsystem": rec["subsystem"],
                "gene_name": hmm_name,
                "source": "SwissProt_AFDBv6",
                "accession": acc,
                "plddt": round(plddt, 2),
                "n_ca": n_ca,
                "hmm_score": round(c["score"], 2),
                "hmm_evalue": c["evalue"],
                "profile_cov": c["profile_cov"],
                "file_path": str(dst),
            })
            covered_hmms.add(hmm_name)
            sp_count += 1
            break
    print(f"[stage2a] Harvested from Swiss-Prot AFDB v6: {sp_count} HMMs", flush=True)

    # 2. Search remaining missing HMMs against RCSB PDB seqres -> single-chain mmCIFs
    rem_for_pdb = [r for r in missing if r["hmm_name"] not in covered_hmms]
    pdb_hits = _run_pyhmmer_top_candidates(rem_for_pdb, PDB_SEQRES_FASTA, cpus=cpus, min_cov=min_cov, top_k=20)
    pdb_count = 0
    for hmm_name, cands in sorted(pdb_hits.items()):
        rec = hmm_by_name[hmm_name]
        for c in cands:
            # target_name like 6b45_A
            tname = c["target_name"]
            if "_" not in tname:
                continue
            pdb_id, chain_id = tname.split("_", 1)
            cif_path = PDB_MMCIF_DIR / f"{pdb_id.lower()}.cif"
            if not cif_path.is_file():
                continue
            fname = f"{_safe_id(hmm_name)}__PDB_{pdb_id.lower()}_{chain_id}.cif"
            dst = pdb_out / fname
            n_ca = extract_single_chain_mmcif(cif_path, chain_id, dst, f"{hmm_name}_{pdb_id}_{chain_id}")
            if n_ca < 30:
                dst.unlink(missing_ok=True)
                continue
            harvested_rows.append({
                "hmm_name": hmm_name,
                "system": rec["system"],
                "subsystem": rec["subsystem"],
                "gene_name": hmm_name,
                "source": "RCSB_PDB",
                "accession": f"{pdb_id.lower()}_{chain_id}",
                "plddt": 100.0,
                "n_ca": n_ca,
                "hmm_score": round(c["score"], 2),
                "hmm_evalue": c["evalue"],
                "profile_cov": c["profile_cov"],
                "file_path": str(dst),
            })
            covered_hmms.add(hmm_name)
            pdb_count += 1
            break
    print(f"[stage2a] Harvested from RCSB PDB (single-chain): {pdb_count} HMMs", flush=True)

    still_missing = [r for r in missing if r["hmm_name"] not in covered_hmms]
    pd.DataFrame(harvested_rows).to_csv(db_dir / "stage2a_manifest.tsv", sep="\t", index=False)
    pd.DataFrame(still_missing).to_csv(db_dir / "stage2a_still_missing.tsv", sep="\t", index=False)

    summary = {
        "total_missing_before": len(missing),
        "harvested_swissprot": sp_count,
        "harvested_pdb": pdb_count,
        "total_harvested_2a": len(harvested_rows),
        "still_missing_after_2a": len(still_missing),
    }
    print(f"[stage2a] Summary: {json.dumps(summary)}", flush=True)
    return summary


def _fetch_sequences_by_id(fasta_path: Path, wanted_ids: set[str]) -> dict[str, str]:
    """Stream a plain or gzipped FASTA and return {seq_id: aa_seq} for wanted_ids."""
    seqs: dict[str, str] = {}
    if not wanted_ids:
        return seqs
    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    cur_id: str | None = None
    chunks: list[str] = []
    with opener(fasta_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(chunks).replace("*", "").strip()
                    if len(seqs) == len(wanted_ids):
                        return seqs
                hdr = line[1:].strip().split()[0]
                if hdr in wanted_ids:
                    cur_id = hdr
                    chunks = []
                else:
                    cur_id = None
            elif cur_id is not None:
                chunks.append(line.strip())
    if cur_id is not None:
        seqs[cur_id] = "".join(chunks).replace("*", "").strip()
    return seqs


def extract_stage2b_reps_gpu(
    db_dir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    cpus: int = 24,
    max_preferred_len: int = 1000,
    max_hard_len: int = 1150,
    min_cov: float = 0.65,
) -> dict:
    """Stage 2B Step 1 (GPU-accelerated): Extract 1 HMM-validated natural full-length rep per missing HMM.

    Uses the HMM consensus sequence as query for 4-GPU parallel MMseqs2-GPU search against
    the 4 AF3 databases (uniref90_pad, uniprot_pad, bfd_pad, mgy_clusters_pad), fetches full-length
    natural `tseq` hits, and strictly validates every candidate with `pyhmmer.hmmer.hmmsearch`.
    """
    import concurrent.futures
    import os
    import tempfile
    import pyhmmer

    db_dir = Path(db_dir).resolve()
    miss_tsv = db_dir / "stage2a_still_missing.tsv"
    still_missing = pd.read_csv(miss_tsv, sep="\t").to_dict("records")
    if not still_missing:
        return {"selected": 0, "unfound": 0}

    hmm_by_name = {r["hmm_name"]: r for r in still_missing}
    fold_work = db_dir / "stage2b_fold_work"
    fold_work.mkdir(parents=True, exist_ok=True)
    cons_faa = fold_work / "missing_consensus.faa"

    # 1. Extract HMM consensus sequences (instant, <1s)
    cons_count = 0
    with open(cons_faa, "w", encoding="utf-8") as fh:
        for rec in still_missing:
            with pyhmmer.plan7.HMMFile(rec["hmm_path"]) as hf:
                hmm = hf.read()
            if hmm is None or not hmm.consensus:
                continue
            seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "A", hmm.consensus.upper())
            if len(seq) < 25:
                continue
            fh.write(f">{rec['hmm_name']}\n{seq}\n")
            cons_count += 1
    print(f"[stage2b-gpu] Wrote {cons_count} HMM consensus queries -> {cons_faa}", flush=True)

    # 2. Fast 2-tier sharded 4-GPU MMseqs2-GPU search:
    #    Tier 1: Shard all queries across 4 GPUs vs bfd_pad (16GB fits 100% in 32GB RTX 5090 VRAM -> ~90s!)
    #    Tier 2: Shard ONLY still-uncovered queries across 4 GPUs vs uniref90_pad (~2-4m!)
    mmseqs_bin = str(cfg["mmseqs_bin"])
    msa_dbs: dict[str, str] = cfg["msa_dbs"]
    gpu_ids = [str(g) for g in (gpus if gpus else ["0", "1", "2", "3"])]
    n_gpus = len(gpu_ids)
    threads_per_worker = str(max(4, cpus // max(1, n_gpus)))

    def _pick_best(cands: list[dict]) -> dict | None:
        pref = [c for c in cands if 40 <= c["target_len"] <= max_preferred_len]
        if pref:
            return max(pref, key=lambda x: x["score"])
        fallback = [c for c in cands if 40 <= c["target_len"] <= max_hard_len]
        if fallback:
            return max(fallback, key=lambda x: x["score"])
        return None

    def _sharded_search_db(query_recs: list[dict], db_name: str, db_path: str) -> dict[str, tuple[str, str]]:
        """Shard query consensus sequences across all GPUs against a single MMseqs2-GPU DB."""
        if not query_recs:
            return {}
        # Build consensus strings for query_recs
        q_pairs: list[tuple[str, str]] = []
        for rec in query_recs:
            with pyhmmer.plan7.HMMFile(rec["hmm_path"]) as hf:
                hmm = hf.read()
            if hmm is None or not hmm.consensus:
                continue
            seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "A", hmm.consensus.upper())
            if len(seq) >= 25:
                q_pairs.append((rec["hmm_name"], seq))
        if not q_pairs:
            return {}

        shards: list[list[tuple[str, str]]] = [[] for _ in range(n_gpus)]
        for i, pair in enumerate(q_pairs):
            shards[i % n_gpus].append(pair)

        t_all = time.monotonic()
        print(
            f"[stage2b-gpu] Sharding {len(q_pairs)} HMM consensus queries across {n_gpus} GPUs vs {db_name}...",
            flush=True,
        )
        merged: dict[str, tuple[str, str]] = {}
        with tempfile.TemporaryDirectory(prefix=f"dh_s2b_{db_name}_", dir=str(fold_work)) as tmp_root:
            tmp_path = Path(tmp_root)

            def _run_shard(s_idx: int, gpu_id: str, pairs: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
                if not pairs:
                    return {}
                t0 = time.monotonic()
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
                wdir = tmp_path / f"shard_{s_idx}"
                wdir.mkdir(parents=True, exist_ok=True)
                q_faa = wdir / "q.faa"
                with open(q_faa, "w", encoding="utf-8") as fh:
                    for qn, qs in pairs:
                        fh.write(f">{qn}\n{qs}\n")
                qdb = wdir / "qDB"
                res_db = wdir / "resDB"
                tsv_out = wdir / "hits.tsv"
                tmp_sub = wdir / "tmp"
                subprocess.run([mmseqs_bin, "createdb", str(q_faa), str(qdb)], check=True, env=env)
                subprocess.run(
                    [
                        mmseqs_bin, "search", str(qdb), str(db_path), str(res_db), str(tmp_sub),
                        "--threads", threads_per_worker,
                        "--num-iterations", "1",
                        "--max-seqs", "25",
                        "-e", "1e-3",
                        "-a",
                        "--gpu", "1",
                    ],
                    check=True,
                    env=env,
                )
                subprocess.run(
                    [
                        mmseqs_bin, "convertalis", str(qdb), str(db_path), str(res_db), str(tsv_out),
                        "--format-output", "query,target,evalue,bits,tlen,tseq",
                        "--threads", threads_per_worker,
                    ],
                    check=True,
                    env=env,
                )
                local_seqs: dict[str, tuple[str, str]] = {}
                if tsv_out.is_file():
                    with open(tsv_out, "r", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            parts = line.rstrip("\n").split("\t")
                            if len(parts) < 6:
                                continue
                            tname = parts[1]
                            tseq = re.sub(r"[^A-Za-z]", "", parts[5]).upper()
                            if 40 <= len(tseq) <= max_hard_len:
                                sid = f"{db_name}|{tname}"
                                if sid not in local_seqs:
                                    local_seqs[sid] = (db_name, tseq)
                shutil.rmtree(wdir, ignore_errors=True)
                print(
                    f"[stage2b-gpu]   [GPU {gpu_id}] {db_name} shard {s_idx}: {len(local_seqs)} seqs "
                    f"in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
                return local_seqs

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
                futs = [
                    ex.submit(_run_shard, idx, gpu_ids[idx], shards[idx])
                    for idx in range(n_gpus)
                    if shards[idx]
                ]
                for fut in concurrent.futures.as_completed(futs):
                    merged.update(fut.result())

        print(
            f"[stage2b-gpu] {db_name} total: {len(merged)} natural seqs in {time.monotonic() - t_all:.1f}s",
            flush=True,
        )
        return merged

    selected: dict[str, dict] = {}
    cand_seqs: dict[str, tuple[str, str]] = {}

    # Tier 1: bfd_pad (16GB, fits in VRAM -> ~90s for all 836 queries across 4 GPUs)
    for db_key in ("bfd", "uniref90"):
        if db_key not in msa_dbs:
            continue
        rem_recs = [r for r in still_missing if r["hmm_name"] not in selected]
        if not rem_recs:
            break
        batch_seqs = _sharded_search_db(rem_recs, db_key, msa_dbs[db_key])
        if not batch_seqs:
            continue
        cand_seqs.update(batch_seqs)
        nat_faa = fold_work / f"candidate_naturals_{db_key}.faa"
        with open(nat_faa, "w", encoding="utf-8") as fh:
            for sid, (_dbn, seq) in batch_seqs.items():
                fh.write(f">{sid}\n{seq}\n")
        hits = _run_pyhmmer_top_candidates(rem_recs, nat_faa, cpus=cpus, evalue=1e-5, min_cov=min_cov, top_k=25)
        added = 0
        for hmm_name, cands in hits.items():
            best = _pick_best(cands)
            if best is not None and best["target_name"] in batch_seqs:
                db_name, seq = batch_seqs[best["target_name"]]
                selected[hmm_name] = {
                    **best,
                    "seq_source": f"AF3_{db_name}",
                    "sequence": seq,
                }
                added += 1
        print(
            f"[stage2b-gpu] After {db_key}: +{added} validated natural reps "
            f"(total {len(selected)}/{len(still_missing)})",
            flush=True,
        )

    # 4. Write reps.faa + manifest for 4-GPU folding
    faa_path = fold_work / "reps.faa"
    rows = []
    with open(faa_path, "w", encoding="utf-8") as fh:
        for hmm_name in sorted(selected.keys()):
            rec = hmm_by_name[hmm_name]
            s = selected[hmm_name]
            rep_id = _safe_id(hmm_name)
            fh.write(f">{rep_id}\n{s['sequence']}\n")
            rows.append({
                "rep_id": rep_id,
                "hmm_name": hmm_name,
                "system": rec["system"],
                "subsystem": rec["subsystem"],
                "gene_name": hmm_name,
                "seq_source": s["seq_source"],
                "target_name": s["target_name"],
                "aa_len": len(s["sequence"]),
                "hmm_score": round(s["score"], 2),
                "hmm_evalue": s["evalue"],
                "profile_cov": s["profile_cov"],
            })

    pd.DataFrame(rows).to_csv(db_dir / "stage2b_reps_manifest.tsv", sep="\t", index=False)
    unfound = [r for r in still_missing if r["hmm_name"] not in selected]
    pd.DataFrame(unfound).to_csv(db_dir / "stage2b_unfound_hmms.tsv", sep="\t", index=False)

    summary = {
        "still_missing_input": len(still_missing),
        "candidate_naturals_pool": len(cand_seqs),
        "selected_for_folding": len(rows),
        "unfound_or_gt_1150aa": len(unfound),
        "reps_faa": str(faa_path),
    }
    print(f"[stage2b-gpu] Extract summary: {json.dumps(summary)}", flush=True)
    return summary


def extract_stage2b_reps(
    db_dir: Path,
    *,
    cpus: int = 24,
    max_preferred_len: int = 1000,
    max_hard_len: int = 1150,
    min_cov: float = 0.65,
) -> dict:
    """Stage 2B Step 1: Extract 1 natural representative sequence per still-missing HMM."""
    db_dir = Path(db_dir).resolve()
    miss_tsv = db_dir / "stage2a_still_missing.tsv"
    still_missing = pd.read_csv(miss_tsv, sep="\t").to_dict("records")
    if not still_missing:
        return {"selected": 0, "unfound": 0}

    hmm_by_name = {r["hmm_name"]: r for r in still_missing}
    selected: dict[str, dict] = {}

    def _pick_best(cands: list[dict]) -> dict | None:
        # Prefer <= max_preferred_len (cleanly folds on 32GB RTX 5090), then <= max_hard_len
        pref = [c for c in cands if 40 <= c["target_len"] <= max_preferred_len]
        if pref:
            return max(pref, key=lambda x: x["score"])
        fallback = [c for c in cands if 40 <= c["target_len"] <= max_hard_len]
        if fallback:
            return max(fallback, key=lambda x: x["score"])
        return None

    # 1. Search PADS Arsenal (6.59M defense-enriched prokaryotic sequences)
    pads_hits = _run_pyhmmer_top_candidates(still_missing, PADS_ARSENAL_FASTA, cpus=cpus, min_cov=min_cov, top_k=20)
    pads_wanted: dict[str, str] = {}
    for hmm_name, cands in pads_hits.items():
        best = _pick_best(cands)
        if best is not None:
            selected[hmm_name] = {**best, "seq_source": "PADS_Arsenal"}
            pads_wanted[hmm_name] = best["target_name"]

    pads_seqs = _fetch_sequences_by_id(PADS_ARSENAL_FASTA, set(pads_wanted.values()))
    for hmm_name, tid in list(pads_wanted.items()):
        seq = pads_seqs.get(tid, "")
        if not seq:
            selected.pop(hmm_name, None)
        else:
            selected[hmm_name]["sequence"] = seq
    print(f"[stage2b] Extracted from PADS Arsenal: {len(selected)}/{len(still_missing)}", flush=True)

    # 2. For any still missing (e.g., 2023-2026 defense systems absent from PADS), search UniRef90
    rem = [r for r in still_missing if r["hmm_name"] not in selected]
    if rem and UNIREF90_FASTA_GZ.is_file():
        print(f"[stage2b] Searching UniRef90 for remaining {len(rem)} HMMs...", flush=True)
        ur_hits = _run_pyhmmer_top_candidates(rem, UNIREF90_FASTA_GZ, cpus=cpus, min_cov=min_cov, top_k=15)
        ur_wanted: dict[str, str] = {}
        for hmm_name, cands in ur_hits.items():
            best = _pick_best(cands)
            if best is not None:
                selected[hmm_name] = {**best, "seq_source": "UniRef90"}
                ur_wanted[hmm_name] = best["target_name"]
        if ur_wanted:
            ur_seqs = _fetch_sequences_by_id(UNIREF90_FASTA_GZ, set(ur_wanted.values()))
            for hmm_name, tid in list(ur_wanted.items()):
                seq = ur_seqs.get(tid, "")
                if not seq:
                    selected.pop(hmm_name, None)
                else:
                    selected[hmm_name]["sequence"] = seq
        print(f"[stage2b] Total extracted after UniRef90: {len(selected)}/{len(still_missing)}", flush=True)

    # Write FASTA + manifest for 4-GPU folding
    fold_work = db_dir / "stage2b_fold_work"
    fold_work.mkdir(parents=True, exist_ok=True)
    faa_path = fold_work / "reps.faa"
    rows = []
    with open(faa_path, "w", encoding="utf-8") as fh:
        for hmm_name in sorted(selected.keys()):
            rec = hmm_by_name[hmm_name]
            s = selected[hmm_name]
            rep_id = _safe_id(hmm_name)
            fh.write(f">{rep_id}\n{s['sequence']}\n")
            rows.append({
                "rep_id": rep_id,
                "hmm_name": hmm_name,
                "system": rec["system"],
                "subsystem": rec["subsystem"],
                "gene_name": hmm_name,
                "seq_source": s["seq_source"],
                "target_name": s["target_name"],
                "aa_len": len(s["sequence"]),
                "hmm_score": round(s["score"], 2),
                "hmm_evalue": s["evalue"],
                "profile_cov": s["profile_cov"],
            })

    pd.DataFrame(rows).to_csv(db_dir / "stage2b_reps_manifest.tsv", sep="\t", index=False)
    unfound = [r for r in still_missing if r["hmm_name"] not in selected]
    pd.DataFrame(unfound).to_csv(db_dir / "stage2b_unfound_hmms.tsv", sep="\t", index=False)

    summary = {
        "still_missing_input": len(still_missing),
        "selected_for_folding": len(rows),
        "unfound_or_too_long": len(unfound),
        "reps_faa": str(faa_path),
    }
    print(f"[stage2b] Extract summary: {json.dumps(summary)}", flush=True)
    return summary


def fold_stage2b_reps(
    db_dir: Path,
    cfg: dict,
    *,
    gpus: list[int] | None = None,
    min_plddt: float = 70.0,
    msa_db_keys: list[str] | None = None,
) -> dict:
    """Stage 2B Step 2: Run 4-GPU MMseqs2-GPU MSA + ESMFold2 on extracted HMM representatives."""
    from defensehub.structure import run_fold, run_msa

    db_dir = Path(db_dir).resolve()
    fold_work = db_dir / "stage2b_fold_work"
    faa_path = fold_work / "reps.faa"
    manifest_df = pd.read_csv(db_dir / "stage2b_reps_manifest.tsv", sep="\t")

    # Stage input into defensehub standard layout: <fold_work>/integrated/defense_proteins.faa
    (fold_work / "integrated").mkdir(parents=True, exist_ok=True)
    shutil.copy2(faa_path, fold_work / "integrated" / "defense_proteins.faa")

    gpu_list = [str(g) for g in (gpus if gpus is not None else [0, 1, 2, 3])]
    fold_cfg = dict(cfg)
    if msa_db_keys:
        fold_cfg["msa_dbs"] = {k: cfg["msa_dbs"][k] for k in msa_db_keys if k in cfg["msa_dbs"]}

    if not (fold_work / "structure" / "msa.done").is_file():
        run_msa(fold_work, fold_cfg, gpus=gpu_list)
    if not (fold_work / "structure" / "fold.done").is_file():
        run_fold(fold_work, fold_cfg, gpus=gpu_list)

    # Filter folded CIFs with fold_plddt >= min_plddt into folded_reps/
    folded_out = db_dir / "folded_reps"
    folded_out.mkdir(parents=True, exist_ok=True)
    for old in folded_out.iterdir():
        if old.is_file():
            old.unlink()

    metrics_df = pd.read_csv(fold_work / "structure" / "fold_metrics.tsv", sep="\t")
    merged = manifest_df.merge(metrics_df, left_on="rep_id", right_on="gene_id", how="left")

    kept_rows = []
    for _, row in merged.iterrows():
        status = str(row.get("fold_status", ""))
        plddt = row.get("fold_plddt")
        cif_file = str(row.get("cif_file", ""))
        if status != "ok" or pd.isna(plddt) or float(plddt) < min_plddt or not cif_file:
            continue
        src_cif = Path(cif_file)
        if not src_cif.is_file():
            src_cif = fold_work / "structure" / "cifs" / Path(cif_file).name
        if not src_cif.is_file():
            continue
        dst = folded_out / f"{row['rep_id']}__ESMFold2.cif"
        shutil.copy2(src_cif, dst)
        kept_rows.append({
            "hmm_name": row["hmm_name"],
            "system": row["system"],
            "subsystem": row["subsystem"],
            "gene_name": row["gene_name"],
            "source": f"ESMFold2_{row['seq_source']}",
            "accession": row["target_name"],
            "plddt": round(float(plddt), 2),
            "ptm": round(float(row["fold_ptm"]), 4) if pd.notna(row.get("fold_ptm")) else "",
            "msa_depth": int(row["msa_depth"]) if pd.notna(row.get("msa_depth")) else 1,
            "file_path": str(dst),
        })

    pd.DataFrame(kept_rows).to_csv(db_dir / "stage2b_folded_manifest.tsv", sep="\t", index=False)
    summary = {
        "total_attempted": len(manifest_df),
        "folded_ok_ge_min_plddt": len(kept_rows),
        "below_threshold_or_failed": len(manifest_df) - len(kept_rows),
    }
    print(f"[stage2b] Fold summary: {json.dumps(summary)}", flush=True)
    return summary


def extract_netflax_subdb(
    db_dir: Path,
    *,
    foldseek_bin: str,
    min_plddt: float = 75.0,
) -> dict:
    """Layer 3: Extract top 1 Toxin + 1 Antitoxin per NetFlax node from local PHOLD Foldseek DB."""
    db_dir = Path(db_dir).resolve()
    nf_dir = db_dir / "netflax_subdb"
    nf_dir.mkdir(parents=True, exist_ok=True)

    nf = pd.read_csv(NETFLAX_TABLE, sep="\t")
    nf_hq = nf[nf["plddt"] >= min_plddt].copy()
    reps = nf_hq.sort_values("plddt", ascending=False).drop_duplicates(subset=["node", "type"])

    # Map netflax:<protein> -> internal numeric key in all_phold_structures.lookup
    wanted = {f"netflax:{row['protein']}": row for _, row in reps.iterrows()}
    id_list_path = nf_dir / "netflax_keys.txt"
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
                node = str(row["node"])
                role = str(row["type"])
                prot = str(row["protein"])
                manifest_rows.append({
                    "target_id": tid,
                    "system": f"NetFlax_TA",
                    "subsystem": f"NetFlax_{node}",
                    "gene_name": f"NetFlax_{node}__{role}_{prot}",
                    "source": "NetFlax_TA",
                    "plddt": round(float(row["plddt"]), 2),
                    "filename": tid,
                    "original_file": str(PHOLD_STRUCT_DB),
                })

    id_list_path.write_text("\n".join(kept_keys) + "\n", encoding="utf-8")
    sub_prefix = nf_dir / "netflax_db"
    for old in nf_dir.glob("netflax_db*"):
        old.unlink()

    # foldseek createsubdb automatically extracts AA, _h, _ss, _ca, .lookup, .source
    subprocess.run(
        [str(foldseek_bin), "createsubdb", str(id_list_path), str(PHOLD_STRUCT_DB), str(sub_prefix)],
        check=True,
    )

    pd.DataFrame(manifest_rows).to_csv(db_dir / "netflax_manifest.tsv", sep="\t", index=False)
    summary = {
        "n_netflax_structures": len(manifest_rows),
        "n_netflax_nodes": len({r["subsystem"] for r in manifest_rows}),
        "subdb_prefix": str(sub_prefix),
    }
    print(f"[layer3-netflax] Extracted: {json.dumps(summary)}", flush=True)
    return summary


def collect_still_uncovered_hmms(
    db_dir: Path,
    df_models_dir: Path = DF_MODELS_DIR,
    cas_models_dir: Path = CAS_MODELS_DIR,
) -> list[dict]:
    """Return DefenseFinder v3 + CasFinder Defense HMMs not yet covered anywhere in current metadata.tsv."""
    covered: set[str] = set()
    meta_path = Path(db_dir) / "metadata.tsv"
    if meta_path.is_file():
        df_meta = pd.read_csv(meta_path, sep="\t", dtype=str).fillna("")
        covered = set(df_meta["gene_name"].str.lower())

    df_map = _parse_df_definitions(df_models_dir)
    cas_map = _parse_cas_definitions(cas_models_dir)

    uncovered: list[dict] = []
    for p in sorted((df_models_dir / "profiles").glob("*.hmm")):
        name = p.stem
        activity, system, subsystem = df_map.get(name, ("Defense", name.split("__")[0], name.split("__")[0]))
        if activity != "Defense" or name.lower() in covered:
            continue
        uncovered.append({
            "hmm_name": name,
            "system": system,
            "subsystem": subsystem,
            "model_source": "DefenseFinder_v3",
            "hmm_path": str(p),
        })
    for p in sorted((cas_models_dir / "profiles").glob("*.hmm")):
        name = p.stem
        _act, system, subsystem = cas_map.get(name, ("Defense", "Cas", "CAS_Other"))
        if name.lower() in covered:
            continue
        uncovered.append({
            "hmm_name": name,
            "system": system,
            "subsystem": subsystem,
            "model_source": "CasFinder_v3",
            "hmm_path": str(p),
        })
    return uncovered


def _extract_uniprot_acc(target_name: str) -> str | None:
    """Parse UniProt accession from strings like 'uniprot|tr|A0A1234567|...' or 'sp|P12345|...'."""
    clean = target_name
    if clean.startswith("uniprot|"):
        clean = clean[len("uniprot|"):]
    parts = clean.split("|")
    if len(parts) >= 2 and parts[0] in ("sp", "tr"):
        return parts[1].strip()
    m = re.match(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:[_.\s]|$)", clean)
    return m.group(1) if m else None


def _fetch_ebi_afdb_one(acc: str, dst_dir: Path, hmm_name: str, min_plddt: float = 70.0) -> tuple[bool, dict]:
    """Query EBI AlphaFold DB API for a UniProt accession and download PDB if pLDDT >= min_plddt."""
    import urllib.request

    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "DefenseHub/0.2"})
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        if not entries or not isinstance(entries, list):
            return False, {"reason": "empty"}
        entry = entries[0]
        plddt = float(entry.get("globalMetricValue") or 0.0)
        if plddt < min_plddt:
            return False, {"reason": f"plddt={plddt:.1f}"}
        pdb_url = entry.get("pdbUrl") or entry.get("cifUrl")
        if not pdb_url:
            return False, {"reason": "no_url"}
        ext = ".cif" if pdb_url.endswith(".cif") else ".pdb"
        dst = dst_dir / f"{_safe_id(hmm_name)}__AFDB_{acc}{ext}"
        req2 = urllib.request.Request(pdb_url, headers={"User-Agent": "DefenseHub/0.2"})
        with urllib.request.urlopen(req2, timeout=30.0) as resp2:
            data = resp2.read()
        if len(data) < 500 or (b"ATOM" not in data):
            return False, {"reason": "bad_body"}
        dst.write_bytes(data)
        return True, {"file_path": str(dst), "plddt": round(plddt, 2), "acc": acc}
    except Exception as exc:
        return False, {"reason": str(exc)}


def rescue_stage2c_afdb(
    db_dir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    cpus: int = 24,
    min_plddt: float = 70.0,
    min_cov: float = 0.65,
) -> dict:
    """Stage 2C-1: Search uncovered HMMs vs uniprot_pad (up to 2,700 aa) and harvest official EBI AFDB models."""
    import concurrent.futures
    import os
    import tempfile
    import pyhmmer

    db_dir = Path(db_dir).resolve()
    afdb_out = db_dir / "harvested_afdb_ebi"
    afdb_out.mkdir(parents=True, exist_ok=True)
    work_dir = db_dir / "stage2c_rescue_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    uncovered = collect_still_uncovered_hmms(db_dir)
    hmm_by_name = {r["hmm_name"]: r for r in uncovered}
    print(f"[stage2c-afdb] Total still-uncovered Defense+Cas HMMs: {len(uncovered)}", flush=True)
    if not uncovered:
        return {"uncovered_input": 0, "harvested_ebi_afdb": 0, "remaining_for_fold": 0}

    # Build consensus queries for all uncovered HMMs
    q_pairs: list[tuple[str, str]] = []
    for rec in uncovered:
        with pyhmmer.plan7.HMMFile(rec["hmm_path"]) as hf:
            hmm = hf.read()
        if hmm is None or not hmm.consensus:
            continue
        seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "A", hmm.consensus.upper())
        if len(seq) >= 25:
            q_pairs.append((rec["hmm_name"], seq))

    mmseqs_bin = str(cfg["mmseqs_bin"])
    uniprot_db = cfg["msa_dbs"]["uniprot"]
    gpu_ids = [str(g) for g in (gpus if gpus else ["1", "2", "3"])]
    n_gpus = len(gpu_ids)
    threads_per_worker = str(max(4, cpus // max(1, n_gpus)))

    shards: list[list[tuple[str, str]]] = [[] for _ in range(n_gpus)]
    for i, pair in enumerate(q_pairs):
        shards[i % n_gpus].append(pair)

    cand_seqs: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="dh_s2c_up_", dir=str(work_dir)) as tmp_root:
        tmp_path = Path(tmp_root)

        def _run_shard(s_idx: int, gpu_id: str, pairs: list[tuple[str, str]]) -> dict[str, str]:
            if not pairs:
                return {}
            t0 = time.monotonic()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            wdir = tmp_path / f"shard_{s_idx}"
            wdir.mkdir(parents=True, exist_ok=True)
            q_faa = wdir / "q.faa"
            with open(q_faa, "w", encoding="utf-8") as fh:
                for qn, qs in pairs:
                    fh.write(f">{qn}\n{qs}\n")
            qdb = wdir / "qDB"
            res_db = wdir / "resDB"
            tsv_out = wdir / "hits.tsv"
            tmp_sub = wdir / "tmp"
            subprocess.run([mmseqs_bin, "createdb", str(q_faa), str(qdb)], check=True, env=env)
            subprocess.run(
                [
                    mmseqs_bin, "search", str(qdb), str(uniprot_db), str(res_db), str(tmp_sub),
                    "--threads", threads_per_worker,
                    "--num-iterations", "1",
                    "--max-seqs", "30",
                    "-e", "1e-3",
                    "-a",
                    "--gpu", "1",
                ],
                check=True,
                env=env,
            )
            subprocess.run(
                [
                    mmseqs_bin, "convertalis", str(qdb), str(uniprot_db), str(res_db), str(tsv_out),
                    "--format-output", "query,target,evalue,bits,tlen,tseq",
                    "--threads", threads_per_worker,
                ],
                check=True,
                env=env,
            )
            local: dict[str, str] = {}
            if tsv_out.is_file():
                with open(tsv_out, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 6:
                            continue
                        tname = parts[1]
                        tseq = re.sub(r"[^A-Za-z]", "", parts[5]).upper()
                        # AFDB covers up to 2700 aa!
                        if 40 <= len(tseq) <= 2700:
                            sid = f"uniprot|{tname}"
                            if sid not in local:
                                local[sid] = tseq
            shutil.rmtree(wdir, ignore_errors=True)
            print(
                f"[stage2c-afdb] [GPU {gpu_id}] uniprot shard {s_idx}: {len(local)} seqs in {time.monotonic() - t0:.1f}s",
                flush=True,
            )
            return local

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
            futs = [ex.submit(_run_shard, idx, gpu_ids[idx], shards[idx]) for idx in range(n_gpus) if shards[idx]]
            for fut in concurrent.futures.as_completed(futs):
                cand_seqs.update(fut.result())

    # Validate UniProt hits with pyhmmer
    up_faa = work_dir / "uniprot_candidates.faa"
    with open(up_faa, "w", encoding="utf-8") as fh:
        for sid, seq in cand_seqs.items():
            fh.write(f">{sid}\n{seq}\n")
    hits = _run_pyhmmer_top_candidates(uncovered, up_faa, cpus=cpus, evalue=1e-5, min_cov=min_cov, top_k=25)

    # Fetch from EBI AlphaFold DB API (parallel per HMM, checking up to top 8 accessions per HMM)
    def _rescue_one_hmm(hmm_name: str, cands: list[dict]) -> dict | None:
        rec = hmm_by_name[hmm_name]
        tried: set[str] = set()
        for c in cands:
            acc = _extract_uniprot_acc(c["target_name"])
            if not acc or acc in tried:
                continue
            tried.add(acc)
            ok, info = _fetch_ebi_afdb_one(acc, afdb_out, hmm_name, min_plddt=min_plddt)
            if ok:
                return {
                    "hmm_name": hmm_name,
                    "system": rec["system"],
                    "subsystem": rec["subsystem"],
                    "gene_name": hmm_name,
                    "source": "EBI_AFDB",
                    "accession": info["acc"],
                    "plddt": info["plddt"],
                    "aa_len": c["target_len"],
                    "hmm_score": round(c["score"], 2),
                    "hmm_evalue": c["evalue"],
                    "profile_cov": c["profile_cov"],
                    "file_path": info["file_path"],
                }
            if len(tried) >= 8:
                break
        return None

    rescued_rows: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_rescue_one_hmm, h, cs): h for h, cs in sorted(hits.items())}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                rescued_rows.append(res)

    rescued_hmms = {r["hmm_name"] for r in rescued_rows}
    pd.DataFrame(rescued_rows).to_csv(db_dir / "stage2c_afdb_manifest.tsv", sep="\t", index=False)

    # Prepare remaining sequences for Step 2C-2 (4-DB MSA + ESMFold2 folding, with domain splitting if > 1000 aa)
    prev_reps: dict[str, dict] = {}
    prev_reps_path = db_dir / "stage2b_reps_manifest.tsv"
    prev_faa_path = db_dir / "stage2b_fold_work" / "reps.faa"
    prev_seqs: dict[str, str] = {}
    if prev_faa_path.is_file():
        cur_id = None
        buf: list[str] = []
        for line in prev_faa_path.read_text(encoding="utf-8").splitlines():
            if line.startswith(">"):
                if cur_id:
                    prev_seqs[cur_id] = "".join(buf)
                cur_id = line[1:].strip().split()[0]
                buf = []
            elif cur_id:
                buf.append(line.strip())
        if cur_id:
            prev_seqs[cur_id] = "".join(buf)
    if prev_reps_path.is_file():
        for r in pd.read_csv(prev_reps_path, sep="\t").to_dict("records"):
            prev_reps[r["hmm_name"]] = r

    rem_rows: list[dict] = []
    rem_faa_entries: list[tuple[str, str]] = []
    for rec in uncovered:
        h = rec["hmm_name"]
        if h in rescued_hmms:
            continue
        # Prefer best validated UniProt hit, else previous Stage 2B rep
        seq = ""
        target_name = ""
        seq_source = ""
        if h in hits and hits[h]:
            best = max(hits[h], key=lambda x: x["score"])
            seq = cand_seqs.get(best["target_name"], "")
            target_name = best["target_name"]
            seq_source = "AF3_uniprot"
        if not seq and h in prev_reps:
            rid = prev_reps[h]["rep_id"]
            seq = prev_seqs.get(rid, "")
            target_name = str(prev_reps[h]["target_name"])
            seq_source = str(prev_reps[h]["seq_source"])
        if not seq:
            continue

        # Domain-split if > 1000 aa so 32 GB RTX 5090 folds with zero OOM
        if len(seq) <= 1000:
            rid = _safe_id(h)
            rem_faa_entries.append((rid, seq))
            rem_rows.append({
                "rep_id": rid, "hmm_name": h, "system": rec["system"], "subsystem": rec["subsystem"],
                "gene_name": h, "seq_source": seq_source, "target_name": target_name, "aa_len": len(seq),
            })
        else:
            # Overlapping 750 aa domains (N-term and C-term, or 3 tiles for > 1350 aa)
            win = 750
            step = max(450, (len(seq) - win) // max(1, (len(seq) - 1) // 650))
            starts = list(range(0, max(1, len(seq) - win + 1), step))
            if starts[-1] + win < len(seq):
                starts.append(len(seq) - win)
            for idx, st in enumerate(starts[:3], start=1):
                subseq = seq[st : st + win]
                rid = _safe_id(f"{h}__dom{idx}")
                rem_faa_entries.append((rid, subseq))
                rem_rows.append({
                    "rep_id": rid, "hmm_name": h, "system": rec["system"], "subsystem": rec["subsystem"],
                    "gene_name": h, "seq_source": f"{seq_source}_dom{idx}", "target_name": target_name, "aa_len": len(subseq),
                })

    rem_faa = work_dir / "rescue_fold_reps.faa"
    with open(rem_faa, "w", encoding="utf-8") as fh:
        for rid, sq in rem_faa_entries:
            fh.write(f">{rid}\n{sq}\n")
    pd.DataFrame(rem_rows).to_csv(work_dir / "rescue_fold_manifest.tsv", sep="\t", index=False)

    summary = {
        "uncovered_input": len(uncovered),
        "harvested_ebi_afdb": len(rescued_rows),
        "remaining_hmms_for_4db_fold": len({r["hmm_name"] for r in rem_rows}),
        "remaining_sequences_for_4db_fold": len(rem_rows),
    }
    print(f"[stage2c-afdb] Summary: {json.dumps(summary)}", flush=True)
    return summary


def rescue_stage2c_fold(
    db_dir: Path,
    cfg: dict,
    *,
    gpus: list[str] | None = None,
    min_plddt: float = 70.0,
) -> dict:
    """Stage 2C-2: Run FULL 4-DB MSA + ESMFold2 on remaining HMMs after EBI AFDB rescue, merge stage2c_manifest.tsv."""
    from defensehub.structure import run_fold, run_msa

    db_dir = Path(db_dir).resolve()
    work_dir = db_dir / "stage2c_rescue_work"
    man_path = work_dir / "rescue_fold_manifest.tsv"
    faa_path = work_dir / "rescue_fold_reps.faa"

    all_rows: list[dict] = []
    afdb_man = db_dir / "stage2c_afdb_manifest.tsv"
    if afdb_man.is_file() and afdb_man.stat().st_size > 0:
        all_rows.extend(pd.read_csv(afdb_man, sep="\t").to_dict("records"))

    folded_kept = 0
    if man_path.is_file() and man_path.stat().st_size > 10 and faa_path.is_file() and faa_path.stat().st_size > 10:
        manifest_df = pd.read_csv(man_path, sep="\t")
        if not manifest_df.empty:
            (work_dir / "integrated").mkdir(parents=True, exist_ok=True)
            shutil.copy2(faa_path, work_dir / "integrated" / "defense_proteins.faa")

            gpu_list = [str(g) for g in (gpus if gpus else ["1", "2", "3"])]
            if not (work_dir / "structure" / "msa.done").is_file():
                # Use ALL 4 AF3 DBs (bfd + uniref90 + uniprot + mgy_clusters) for maximum MSA depth!
                run_msa(work_dir, cfg, gpus=gpu_list)
            if not (work_dir / "structure" / "fold.done").is_file():
                run_fold(work_dir, cfg, gpus=gpu_list)

            folded_out = db_dir / "folded_reps_rescue"
            folded_out.mkdir(parents=True, exist_ok=True)
            metrics_df = pd.read_csv(work_dir / "structure" / "fold_metrics.tsv", sep="\t")
            merged = manifest_df.merge(metrics_df, left_on="rep_id", right_on="gene_id", how="left")
            for _, row in merged.iterrows():
                if str(row.get("fold_status", "")) != "ok":
                    continue
                plddt = row.get("fold_plddt")
                if pd.isna(plddt) or float(plddt) < min_plddt:
                    continue
                cif_name = Path(str(row.get("cif_file", ""))).name
                src_cif = work_dir / "structure" / "cifs" / cif_name
                if not src_cif.is_file():
                    continue
                dst = folded_out / f"{row['rep_id']}__ESMFold2_4DB.cif"
                shutil.copy2(src_cif, dst)
                all_rows.append({
                    "hmm_name": row["hmm_name"],
                    "system": row["system"],
                    "subsystem": row["subsystem"],
                    "gene_name": row["gene_name"],
                    "source": f"ESMFold2_4DB_{row['seq_source']}",
                    "accession": row["target_name"],
                    "plddt": round(float(plddt), 2),
                    "file_path": str(dst),
                })
                folded_kept += 1

    pd.DataFrame(all_rows).to_csv(db_dir / "stage2c_manifest.tsv", sep="\t", index=False)
    summary = {
        "total_stage2c_structures": len(all_rows),
        "total_stage2c_unique_hmms": len({r["hmm_name"] for r in all_rows}),
        "folded_4db_kept": folded_kept,
    }
    print(f"[stage2c-fold] Summary: {json.dumps(summary)}", flush=True)
    return summary
