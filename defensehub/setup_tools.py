"""Setup, environment diagnostics (`doctor`), DB release packaging & installation helpers."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from .config import USER_CONFIG_PATH, USER_DATA_DIR

DEFAULT_DB_RELEASE_URL = (
    "https://github.com/Phoenix-Chen-Git/DefenseHub/releases/latest/download/defensehub-db-v3.tar.gz"
)

_RUNTIME_DB_GLOBS = (
    "defense_foldseek_db/defense_db",
    "defense_foldseek_db/defense_db.*",
    "defense_foldseek_db/defense_db_*",
    "defense_foldseek_db/metadata.tsv",
    "defense_foldseek_db/db_info.json",
    "prostt5_cnn/model.pt",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_db_release(db_dir: str | Path, out_tarball: str | Path) -> dict:
    """Package ONLY the lean runtime DefenseStructDB + ProstT5 CNN head into a distributable .tar.gz."""
    db_root = Path(db_dir).resolve()
    out_path = Path(out_tarball).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    seen: set[Path] = set()
    for pat in _RUNTIME_DB_GLOBS:
        for p in sorted(db_root.glob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)

    required = [
        db_root / "defense_foldseek_db" / "defense_db",
        db_root / "defense_foldseek_db" / "metadata.tsv",
        db_root / "prostt5_cnn" / "model.pt",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot pack DB release; missing required runtime files: {missing}")

    with tarfile.open(out_path, "w:gz") as tf:
        for f in files:
            arcname = f.relative_to(db_root).as_posix()
            tf.add(f, arcname=arcname)

    digest = sha256_file(out_path)
    sha_path = out_path.with_suffix(out_path.suffix + ".sha256")
    sha_path.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")

    return {
        "tarball": str(out_path),
        "sha256_file": str(sha_path),
        "sha256": digest,
        "n_files": len(files),
        "size_bytes": out_path.stat().st_size,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        target = (dest_resolved / member.name).resolve()
        if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
            raise ValueError(f"Unsafe path in tarball: {member.name}")
    try:
        tf.extractall(path=dest_resolved, filter="data")
    except TypeError:
        tf.extractall(path=dest_resolved)


def install_db_bundle(
    dest_dir: str | Path | None = None,
    *,
    from_file: str | Path | None = None,
    url: str | None = None,
    expected_sha256: str | None = None,
    save_config: bool = False,
) -> dict:
    """Install the pre-built DefenseStructDB v3 + ProstT5 CNN bundle from a tarball or URL."""
    dest = Path(dest_dir).expanduser().resolve() if dest_dir else (USER_DATA_DIR / "db").resolve()
    dest.mkdir(parents=True, exist_ok=True)

    tmp_tar: Path | None = None
    if from_file:
        tar_path = Path(from_file).expanduser().resolve()
        if not tar_path.is_file():
            raise FileNotFoundError(f"DB bundle tarball not found: {tar_path}")
    else:
        dl_url = url or DEFAULT_DB_RELEASE_URL
        tmp_tar = dest / "_defensehub_db_download.tar.gz"
        print(f"[download-db] Downloading {dl_url} -> {tmp_tar}...", flush=True)
        req = urllib.request.Request(dl_url, headers={"User-Agent": "DefenseHub/0.2"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_tar, "wb") as out_fh:
            shutil.copyfileobj(resp, out_fh)
        tar_path = tmp_tar

    try:
        actual_sha = sha256_file(tar_path)
        if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")

        with tarfile.open(tar_path, "r:gz") as tf:
            _safe_extract_tar(tf, dest)
    finally:
        if tmp_tar and tmp_tar.exists():
            tmp_tar.unlink(missing_ok=True)

    db_file = dest / "defense_foldseek_db" / "defense_db"
    meta_file = dest / "defense_foldseek_db" / "metadata.tsv"
    cnn_file = dest / "prostt5_cnn" / "model.pt"
    for req_f in (db_file, meta_file, cnn_file):
        if not req_f.is_file():
            raise RuntimeError(f"Unpacked bundle is missing expected file: {req_f}")

    info_path = dest / "defense_foldseek_db" / "db_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}

    if save_config:
        USER_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        cur = json.loads(USER_CONFIG_PATH.read_text(encoding="utf-8")) if USER_CONFIG_PATH.is_file() else {}
        cur["defense_foldseek_db"] = str(db_file)
        cur["prostt5_cnn_ckpt"] = str(cnn_file)
        USER_CONFIG_PATH.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")

    return {
        "db_dir": str(dest),
        "defense_foldseek_db": str(db_file),
        "prostt5_cnn_ckpt": str(cnn_file),
        "n_structures": info.get("n_structures"),
        "sha256": actual_sha,
        "saved_user_config": str(USER_CONFIG_PATH) if save_config else None,
    }


def build_manifest_from_dir(genomes_dir: str | Path, out_tsv: str | Path) -> Path:
    """Auto-generate a batch manifest TSV from a directory of FASTA files."""
    from .slurm import discover_samples

    samples = discover_samples(input_path=str(genomes_dir))
    rows = []
    for sample, fasta in samples:
        rows.append({
            "sample_id": sample,
            "plate": "",
            "well": "",
            "species": sample,
            "genus": "",
            "family": "",
            "strain_id": sample,
            "fasta": str(fasta),
        })
    import pandas as pd

    out_path = Path(out_tsv).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    return out_path


def _check_executable(cmd_or_path: str) -> tuple[bool, str]:
    p = Path(cmd_or_path)
    if p.is_file() and os.access(p, os.X_OK):
        return True, str(p)
    found = shutil.which(cmd_or_path)
    if found:
        return True, found
    return False, cmd_or_path


def run_doctor(cfg: dict) -> dict:
    """Inspect environment, binaries, GPUs, models, and databases for DefenseHub."""
    checks: list[dict] = []

    def _add(category: str, name: str, ok: bool, detail: str, required: bool = True) -> None:
        status = "OK" if ok else ("MISSING" if required else "OPTIONAL")
        checks.append({
            "category": category,
            "name": name,
            "status": status,
            "required": required,
            "detail": detail,
        })

    # 1. Core Python & CLI binaries
    for key, label, req in (
        ("python_main", "Main Python (prep/DF/GeneCLR/ProstT5)", True),
        ("python_dp", "DefensePredictor Python", True),
        ("defense_finder_bin", "defense-finder CLI", True),
        ("hmmsearch", "HMMER hmmsearch", True),
        ("foldseek_bin", "Foldseek binary", True),
        ("mmseqs_bin", "MMseqs2 binary", True),
        ("python_esmfold2", "ESMFold2 Python (Stage 4 optional)", False),
    ):
        ok, loc = _check_executable(str(cfg.get(key, "")))
        _add("binaries", label, ok, loc, required=req)

    # 2. Core databases & weights
    db_prefix = Path(cfg.get("defense_foldseek_db", ""))
    db_ok = db_prefix.is_file() and (db_prefix.parent / "metadata.tsv").is_file()
    db_detail = str(db_prefix)
    info_p = db_prefix.parent / "db_info.json"
    if db_ok and info_p.is_file():
        try:
            info = json.loads(info_p.read_text(encoding="utf-8"))
            db_detail = f"{db_prefix} ({info.get('n_structures', '?')} structures, {info.get('n_systems', '?')} systems)"
        except Exception:
            pass
    _add("databases", "DefenseStructDB (Foldseek)", db_ok, db_detail, required=True)

    cnn_p = Path(cfg.get("prostt5_cnn_ckpt", ""))
    _add("databases", "ProstT5 CNN head", cnn_p.is_file(), str(cnn_p), required=True)

    p5_dir = Path(cfg.get("prostt5_model_dir", ""))
    _add("models", "ProstT5_fp16 encoder", p5_dir.is_dir(), str(p5_dir), required=True)

    df_mod = Path(cfg.get("df_models_dir", ""))
    _add("models", "DefenseFinder models", df_mod.is_dir(), str(df_mod), required=True)

    gclr_mod = Path(cfg.get("geneclr_models", ""))
    _add("models", "GeneCLR-DF weights", gclr_mod.is_dir(), str(gclr_mod), required=True)

    # 3. Optional Stage 4 (ESMFold2 + AF3 MSA DBs)
    esm_root = Path(cfg.get("esmfold2_root", ""))
    _add("structure", "ESMFold2 install root", esm_root.is_dir(), str(esm_root), required=False)
    for db_name, mpath in (cfg.get("msa_dbs") or {}).items():
        mp = Path(mpath) if mpath else Path("")
        _add("structure", f"MSA DB ({db_name})", bool(mpath) and mp.is_file(), mpath or "<unset>", required=False)

    # 4. GPU check
    gpu_ok = False
    gpu_detail = "No nvidia-smi detected (CPU-only mode)"
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=True,
            )
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                gpu_ok = True
                gpu_detail = f"{len(lines)} GPU(s): " + "; ".join(lines[:4])
        except Exception as exc:
            gpu_detail = f"nvidia-smi error: {exc}"
    _add("hardware", "CUDA GPUs", gpu_ok, gpu_detail, required=False)

    n_missing_req = sum(1 for c in checks if c["status"] == "MISSING")
    return {
        "healthy_core": n_missing_req == 0,
        "n_ok": sum(1 for c in checks if c["status"] == "OK"),
        "n_missing_required": n_missing_req,
        "n_optional_missing": sum(1 for c in checks if c["status"] == "OPTIONAL"),
        "checks": checks,
    }


def format_doctor_report(report: dict) -> str:
    lines = ["DefenseHub Environment & Database Check", "=" * 44]
    for c in report["checks"]:
        tag = {"OK": "[OK]      ", "MISSING": "[MISSING] ", "OPTIONAL": "[OPTIONAL]"}[c["status"]]
        lines.append(f"{tag} {c['name']}: {c['detail']}")
    lines.append("-" * 44)
    if report["healthy_core"]:
        lines.append(
            f"Core 4-engine pipeline READY ({report['n_ok']} OK, {report['n_optional_missing']} optional unset)."
        )
    else:
        lines.append(
            f"Core pipeline INCOMPLETE: {report['n_missing_required']} required component(s) missing."
        )
    return "\n".join(lines)
