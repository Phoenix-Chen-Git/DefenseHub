"""Build and maintain DefenseHub's Defense-only Foldseek structural database (DefenseStructDB).

Four-layer assembly:
1. Official DefenseFinder Wiki validated monomer PDBs (478 structures).
2. Stage 2A Harvested structures (`stage2a_manifest.tsv`: Swiss-Prot AFDB v6 + RCSB PDB single-chain)
   covering DefenseFinder v3.1.0 + CasFinder HMM profiles absent from the 2024 Wiki.
3. Stage 2B ESMFold2-folded natural representatives (`stage2b_folded_manifest.tsv`) for remaining HMMs.
4. Layer 3 NetFlax Toxin-Antitoxin structural sub-DB (`netflax_subdb/netflax_db` + `netflax_manifest.tsv`),
   concatenated directly into the Foldseek DB preserving full-atom 3Di representations.
5. Any user-supplied extra `.pdb` / `.cif` directory (`--extra-dir`).
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

WIKI_BASE_URL = "https://defensefinder.mdmlab.fr/wiki"
MONOMER_RE = re.compile(
    r"^(?P<structure>.+?)[,.](?P<protein>.+?)[,.](?P<sid>.+?)[,.](?P<tag>[A-Za-z0-9_]+)-plddts_(?P<plddt>[0-9.]+)\.pdb$"
)
SIMPLE_MONOMER_RE = re.compile(
    r"^(?P<protein>.+?)-plddts_(?P<plddt>[0-9.]+)\.pdb$"
)


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def _load_wiki_index(metadata_dir: Path) -> dict[str, dict]:
    """Map lowercased structure_system / protein -> system, subsystem from structure_index.json."""
    idx_path = metadata_dir / "structure_index.json"
    by_prot: dict[str, dict] = {}
    if not idx_path.is_file():
        return by_prot
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    for hit in data.get("hits", []):
        if hit.get("prediction_type") != "monomer":
            continue
        prots = hit.get("proteins_in_the_prediction") or []
        for p in prots:
            by_prot[str(p).lower()] = {
                "system": str(hit.get("system") or ""),
                "subsystem": str(hit.get("subsystem") or ""),
                "type": str(hit.get("type") or ""),
            }
    return by_prot


def _parse_wiki_monomers(metadata_dir: Path) -> list[dict]:
    tree_path = metadata_dir / "public_tree_files.tsv"
    if not tree_path.is_file():
        return []
    records: list[dict] = []
    for line in tree_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        typ, public_path, filename = parts
        if typ != "blob" or not filename.endswith(".pdb") or "-plddts_" not in filename:
            continue
        m = MONOMER_RE.match(filename)
        if m:
            structure_sys = m.group("structure")
            protein = m.group("protein")
            sid = m.group("sid")
            tag = m.group("tag")
            plddt = m.group("plddt")
        else:
            m2 = SIMPLE_MONOMER_RE.match(filename)
            if not m2:
                continue
            protein = m2.group("protein")
            structure_sys = protein.split("__", 1)[0]
            sid = "0"
            tag = "Wiki"
            plddt = m2.group("plddt")
        pparts = public_path.split("/")
        if len(pparts) < 3:
            continue
        sys_dir = pparts[1]
        quoted = urllib.parse.quote(filename, safe=",._-")
        records.append({
            "system_dir": sys_dir,
            "filename": filename,
            "structure_system": structure_sys,
            "protein": protein,
            "sid": sid,
            "tag": tag,
            "plddt": plddt,
            "url": f"{WIKI_BASE_URL}/{sys_dir}/{quoted}",
        })
    return records


def _download_one(url: str, dest: Path, timeout: float = 25.0) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DefenseHub/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if b"ATOM" not in data:
            return False, "No ATOM records"
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True, "ok"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, str(exc)


def _write_lookup_from_headers(db_prefix: Path) -> None:
    """Write clean compact <db_prefix>.lookup and <db_prefix>.source from <db_prefix>_h."""
    h_data = Path(f"{db_prefix}_h").read_bytes()
    h_idx_lines = Path(f"{db_prefix}_h.index").read_text(encoding="utf-8").splitlines()
    lookup_lines: list[str] = []
    source_lines: list[str] = []
    for line in h_idx_lines:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        key, offset, length = parts[0], int(parts[1]), int(parts[2])
        raw = h_data[offset : offset + length].rstrip(b"\x00\r\n")
        name = raw.decode("utf-8", errors="replace").split()[0] if raw else key
        lookup_lines.append(f"{key}\t{name}\t0")
        source_lines.append(f"{key}\t{name}")
    Path(f"{db_prefix}.lookup").write_text("\n".join(lookup_lines) + "\n", encoding="utf-8")
    Path(f"{db_prefix}.source").write_text("\n".join(source_lines) + "\n", encoding="utf-8")


def build_defense_foldseek_db(
    out_dir: Path,
    *,
    foldseek_bin: str,
    wiki_metadata_dir: Path | None = None,
    local_pdb_dir: Path | None = None,
    extra_dirs: list[Path] | None = None,
    download_missing: bool = True,
    include_expanded: bool = True,
    keep_structures: bool = False,
    workers: int = 16,
) -> dict:
    """Assemble defense PDB/CIF structures + NetFlax sub-DB, write metadata.tsv, and build Foldseek DB."""
    out_dir = Path(out_dir).resolve()
    structs_dir = out_dir / "structures"
    cache_dir = out_dir / "wiki_cache"
    structs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Index any already-cached local PDBs by filename
    local_by_name: dict[str, Path] = {}
    if local_pdb_dir and Path(local_pdb_dir).is_dir():
        for p in Path(local_pdb_dir).rglob("*.pdb"):
            local_by_name[p.name] = p

    wiki_meta_map = _load_wiki_index(Path(wiki_metadata_dir)) if wiki_metadata_dir else {}
    wiki_records = _parse_wiki_monomers(Path(wiki_metadata_dir)) if wiki_metadata_dir else []

    # Prepare download jobs for Wiki monomers not yet cached
    to_download: list[tuple[dict, Path]] = []
    resolved_wiki: list[tuple[dict, Path]] = []
    for rec in wiki_records:
        if rec["filename"] in local_by_name:
            resolved_wiki.append((rec, local_by_name[rec["filename"]]))
        else:
            cached = cache_dir / rec["system_dir"] / rec["filename"]
            if cached.is_file() and cached.stat().st_size > 100:
                resolved_wiki.append((rec, cached))
            elif download_missing:
                to_download.append((rec, cached))

    downloaded = 0
    failed = 0
    if to_download:
        print(f"[defense-db] Downloading {len(to_download)} Wiki monomer PDBs...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_download_one, rec["url"], dest): (rec, dest) for rec, dest in to_download}
            for fut in concurrent.futures.as_completed(futs):
                rec, dest = futs[fut]
                ok, _msg = fut.result()
                if ok:
                    downloaded += 1
                    resolved_wiki.append((rec, dest))
                else:
                    failed += 1
        print(f"[defense-db] Downloaded {downloaded}/{len(to_download)} (failed: {failed})", flush=True)

    # Clear previous files in structures/ for a clean deterministic DB build
    for old in structs_dir.iterdir():
        if old.is_file() or old.is_symlink():
            old.unlink()

    meta_rows: list[dict] = []
    used_ids: set[str] = set()

    def _register_struct(src_path: Path, base_id: str, row: dict) -> None:
        ext = src_path.suffix.lower()
        tid = _safe_id(base_id)
        if tid in used_ids:
            k = 2
            while f"{tid}_{k}" in used_ids:
                k += 1
            tid = f"{tid}_{k}"
        used_ids.add(tid)
        dst = structs_dir / f"{tid}{ext}"
        shutil.copy2(src_path, dst)
        row["target_id"] = tid
        row["filename"] = dst.name
        meta_rows.append(row)

    # 1. Register Layer 1: Wiki monomers
    resolved_wiki.sort(key=lambda pair: (pair[0]["system_dir"], pair[0]["filename"]))
    for rec, path in resolved_wiki:
        info = wiki_meta_map.get(rec["protein"].lower(), {})
        system = info.get("system") or rec["structure_system"]
        subsystem = info.get("subsystem") or rec["structure_system"]
        src_type = info.get("type") or ("Validated" if rec["tag"] == "V" else rec["tag"])
        base_id = f"{rec['protein']}__{rec['sid']}_{rec['tag']}"
        _register_struct(path, base_id, {
            "system": system,
            "subsystem": subsystem,
            "gene_name": rec["protein"],
            "source": f"DefenseFinder_Wiki_{src_type}",
            "activity": "Defense",
            "plddt": rec["plddt"],
            "original_file": str(path),
        })

    # 2. Register expanded layers (2A Swiss-Prot/PDB, 2B ESMFold2, 2C Rescue, v3 PADLOC/MultiRep/TADB3/ADF)
    if include_expanded:
        for manifest_name in (
            "stage2a_manifest.tsv",
            "stage2b_folded_manifest.tsv",
            "stage2c_manifest.tsv",
            "v3_padloc_manifest.tsv",
            "v3_multirep_manifest.tsv",
            "v3_tadb3_manifest.tsv",
            "v3_adf_manifest.tsv",
        ):
            mpath = out_dir / manifest_name
            if not mpath.is_file() or mpath.stat().st_size == 0:
                continue
            mdf = pd.read_csv(mpath, sep="\t", dtype=str).fillna("")
            for r in mdf.to_dict(orient="records"):
                fpath = Path(r.get("file_path", ""))
                if not fpath.is_file():
                    continue
                base_id = f"{r['gene_name']}__{r['source']}_{r.get('accession', '')}"
                _register_struct(fpath, base_id, {
                    "system": r.get("system", ""),
                    "subsystem": r.get("subsystem", ""),
                    "gene_name": r.get("gene_name", ""),
                    "source": r.get("source", "Expanded_Defense"),
                    "activity": r.get("activity") or "Defense",
                    "plddt": r.get("plddt", ""),
                    "original_file": str(fpath),
                })

    # 3. Register any extra user-supplied PDB/CIF structures
    for edir in (extra_dirs or []):
        ep = Path(edir)
        if not ep.is_dir():
            continue
        for p in sorted(ep.rglob("*")):
            if p.suffix.lower() not in (".pdb", ".cif", ".mmcif") or not p.is_file():
                continue
            stem = p.stem
            parts = stem.split("__")
            system = parts[0] if parts else stem
            gene = stem
            _register_struct(p, f"EXTRA__{stem}", {
                "system": system,
                "subsystem": system,
                "gene_name": gene,
                "source": "Custom_Defense",
                "activity": "Defense",
                "plddt": "",
                "original_file": str(p),
            })

    if not meta_rows:
        raise RuntimeError("No defense structure files found to build Foldseek database.")

    # Build Foldseek DB from structures/ (Layers 1 + 2 + v3 files + Custom)
    db_prefix = out_dir / "defense_db"
    for old in out_dir.glob("defense_db*"):
        if old.is_file() or old.is_symlink():
            old.unlink()

    # Collect pre-built Foldseek sub-DBs to concatenate (Layer 3 NetFlax TA + Layer 7 PHOLD AcrDB)
    subdbs_to_concat: list[tuple[str, Path, Path, str]] = []
    if include_expanded:
        for label, sub_p, man_p, default_act in (
            ("Layer 3 NetFlax TA", out_dir / "netflax_subdb" / "netflax_db", out_dir / "netflax_manifest.tsv", "Defense"),
            ("Layer 7 PHOLD AcrDB", out_dir / "acr_subdb" / "acr_db", out_dir / "acr_manifest.tsv", "Antidefense"),
        ):
            if sub_p.is_file() and man_p.is_file() and man_p.stat().st_size > 0:
                subdbs_to_concat.append((label, sub_p, man_p, default_act))

    if subdbs_to_concat:
        cur_prefix = out_dir / "_tmp_concat_0"
        for old in out_dir.glob("_tmp_concat_*"):
            if old.is_file() or old.is_symlink():
                old.unlink()
        cmd = [str(foldseek_bin), "createdb", str(structs_dir), str(cur_prefix)]
        print(f"[defense-db] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

        for idx, (label, sub_p, man_p, default_act) in enumerate(subdbs_to_concat, start=1):
            is_last = idx == len(subdbs_to_concat)
            next_prefix = db_prefix if is_last else (out_dir / f"_tmp_concat_{idx}")
            print(f"[defense-db] Concatenating {label} sub-DB...", flush=True)
            for suffix in ("", "_h", "_ss", "_ca"):
                subprocess.run(
                    [
                        str(foldseek_bin), "concatdbs",
                        f"{cur_prefix}{suffix}", f"{sub_p}{suffix}", f"{next_prefix}{suffix}",
                        "--threads", "1",
                    ],
                    check=True,
                )
            cur_prefix = next_prefix

            sub_df = pd.read_csv(man_p, sep="\t", dtype=str).fillna("")
            for r in sub_df.to_dict(orient="records"):
                meta_rows.append({
                    "target_id": r["target_id"],
                    "system": r["system"],
                    "subsystem": r["subsystem"],
                    "gene_name": r["gene_name"],
                    "source": r["source"],
                    "activity": r.get("activity") or default_act,
                    "plddt": r["plddt"],
                    "filename": r["filename"],
                    "original_file": r["original_file"],
                })

        _write_lookup_from_headers(db_prefix)
        for old in out_dir.glob("_tmp_concat_*"):
            if old.is_file() or old.is_symlink():
                old.unlink()
    else:
        cmd = [str(foldseek_bin), "createdb", str(structs_dir), str(db_prefix)]
        print(f"[defense-db] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    # Remove temporary duplicate staging copy unless explicitly requested
    if not keep_structures and structs_dir.is_dir():
        shutil.rmtree(structs_dir)

    # Write metadata.tsv
    meta_path = out_dir / "metadata.tsv"
    cols = ["target_id", "system", "subsystem", "gene_name", "source", "activity", "plddt", "filename", "original_file"]
    with open(meta_path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in meta_rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")

    by_source: dict[str, int] = {}
    by_activity: dict[str, int] = {}
    for r in meta_rows:
        s = str(r.get("source", "Unknown"))
        by_source[s] = by_source.get(s, 0) + 1
        a = str(r.get("activity", "Defense"))
        by_activity[a] = by_activity.get(a, 0) + 1

    summary = {
        "n_structures": len(meta_rows),
        "n_systems": len({r["system"] for r in meta_rows if r["system"]}),
        "n_subsystems": len({r["subsystem"] for r in meta_rows if r["subsystem"]}),
        "by_activity": by_activity,
        "by_source": by_source,
        "downloaded": downloaded,
        "download_failed": failed,
        "db_prefix": str(db_prefix),
        "metadata_tsv": str(meta_path),
    }
    (out_dir / "db_info.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[defense-db] Built DB: {summary['n_structures']} structures across {summary['n_systems']} systems "
        f"({summary['by_source']}) -> {db_prefix}",
        flush=True,
    )
    return summary
