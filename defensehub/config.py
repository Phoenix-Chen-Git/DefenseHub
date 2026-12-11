"""Portable layered configuration for DefenseHub.

Resolution order (lowest -> highest priority):
1. Portable auto-discovered defaults (PATH binaries, active Python, repo/user DB dir,
   optional local cluster fallbacks only when present on disk).
2. User config file: ``~/.config/defensehub/config.json`` (if present).
3. ``DEFENSEHUB_CONFIG`` environment variable JSON path (if set).
4. Explicit ``--config <json>`` argument passed to CLI / ``load_config(path)``.
5. Explicit environment variable overrides (``DEFENSEHUB_DB_DIR``,
   ``DEFENSEHUB_PROSTT5_MODEL_DIR``, ``DEFENSEHUB_DF_MODELS_DIR``,
   ``DEFENSEHUB_GENECLR_MODELS``, ``DEFENSEHUB_ESMFOLD2_ROOT``,
   ``DEFENSEHUB_FOLD_MODE``, ``DEFENSEHUB_PYTHON_MAIN``, ``DEFENSEHUB_PYTHON_DP``).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
USER_CONFIG_PATH = Path.home() / ".config" / "defensehub" / "config.json"
USER_DATA_DIR = Path.home() / ".local" / "share" / "defensehub"

# Optional known cluster locations used ONLY when present on disk and not on PATH.
_FALLBACKS = {
    "python_main": "/home/shuaiyuchen/Strain_atlas1.0/.venv-geneclr/bin/python",
    "python_dp": "/home/shuaiyuchen/envs/defense-predictor/bin/python",
    "python_esmfold2": "/opt/esmfold2/env/bin/python",
    "esmfold2_root": "/opt/esmfold2",
    "defense_finder_bin": "/home/shuaiyuchen/Strain_atlas1.0/.venv-geneclr/bin/defense-finder",
    "df_models_dir": "/home/shuaiyuchen/Strain_atlas1.0/models",
    "hmmsearch": "/home/shuaiyuchen/envs/eggnog_mapper/bin/hmmsearch",
    "geneclr_models": "/home/shuaiyuchen/Strain_atlas1.0/geneclr_models",
    "prostt5_model_dir": "/data1/shared/reference/phold_db/models--Rostlab--ProstT5_fp16",
    "mmseqs_bin": "/home/shuaiyuchen/envs/alphafold3/bin/mmseqs",
    "foldseek_bin": "/home/shuaiyuchen/envs/foldseek/bin/foldseek",
    "wiki_metadata_dir": "/data1/shared/models/defenseSAGE/defense_gold/defensefinder_wiki_metadata",
    "wiki_local_pdb_dir": "/data1/shared/models/defenseSAGE/defense_gold/defensefinder_wiki_validated/strict_v_pdb",
    "msa_bfd": "/data1/shared/models/alphafold3/mmseqs_databases/bfd_pad",
    "msa_uniref90": "/data1/shared/models/alphafold3/mmseqs_databases/uniref90_pad",
    "msa_uniprot": "/data1/shared/models/alphafold3/mmseqs_databases/uniprot_pad",
    "msa_mgy": "/data1/shared/models/alphafold3/mmseqs_databases/mgy_clusters_pad",
}


def _which_or_fallback(cmd: str, fallback_key: str) -> str:
    found = shutil.which(cmd)
    if found:
        return found
    fb = _FALLBACKS.get(fallback_key, "")
    if fb and Path(fb).exists():
        return fb
    return cmd


def _path_or_fallback(primary: Path | None, fallback_key: str, default_str: str) -> str:
    if primary and primary.exists():
        return str(primary)
    fb = _FALLBACKS.get(fallback_key, "")
    if fb and Path(fb).exists():
        return fb
    return default_str


def resolve_db_dir(explicit_db_dir: str | Path | None = None) -> Path:
    """Locate the DefenseHub database directory (contains defense_foldseek_db/ & prostt5_cnn/)."""
    candidates: list[Path] = []
    if explicit_db_dir:
        candidates.append(Path(explicit_db_dir).expanduser())
    env_db = os.environ.get("DEFENSEHUB_DB_DIR")
    if env_db:
        candidates.append(Path(env_db).expanduser())
    candidates.append(_REPO_ROOT / "db")
    candidates.append(USER_DATA_DIR / "db")

    for cand in candidates:
        if (cand / "defense_foldseek_db" / "defense_db").is_file():
            return cand.resolve()
    return (candidates[0] if candidates else (USER_DATA_DIR / "db")).resolve()


def _resolve_python_main() -> str:
    # Prefer an environment that has defense_finder/pyrodigal, falling back cleanly to sys.executable
    fb = _FALLBACKS["python_main"]
    cur = Path(sys.executable)
    if (cur.parent / "defense-finder").exists():
        return str(cur)
    if Path(fb).exists():
        return fb
    return str(cur)


def _resolve_python_dp() -> str:
    fb = _FALLBACKS["python_dp"]
    if Path(fb).exists():
        return fb
    return _resolve_python_main()


def _resolve_df_models() -> str:
    # DefenseFinder default location: ~/.macsyfinder/models
    home_models = Path.home() / ".macsyfinder" / "models"
    fb = Path(_FALLBACKS["df_models_dir"])
    if fb.is_dir():
        return str(fb)
    if home_models.is_dir():
        return str(home_models)
    return str(home_models)


def build_defaults(db_dir: Path | None = None) -> dict:
    """Build portable default configuration dict."""
    db_root = resolve_db_dir(db_dir)
    py_main = _resolve_python_main()
    py_dp = _resolve_python_dp()
    esm_root = _path_or_fallback(None, "esmfold2_root", "/opt/esmfold2")
    py_esm = _path_or_fallback(Path(esm_root) / "env" / "bin" / "python", "python_esmfold2", py_main)

    return {
        # Python interpreters
        "python_main": py_main,
        "python_dp": py_dp,
        "python_esmfold2": py_esm,
        "esmfold2_root": esm_root,
        # DefenseFinder
        "defense_finder_bin": _which_or_fallback("defense-finder", "defense_finder_bin"),
        "df_models_dir": _resolve_df_models(),
        "hmmsearch": _which_or_fallback("hmmsearch", "hmmsearch"),
        # GeneCLR-DF offline weights (classifier ckpt + ESM2-35M)
        "geneclr_models": _path_or_fallback(db_root / "geneclr_models", "geneclr_models", str(db_root / "geneclr_models")),
        # Stage 2d: ProstT5 whole-genome AA->3Di + Foldseek pre-screen (4th discovery engine)
        "prostt5_model_dir": _path_or_fallback(
            db_root / "prostt5_fp16",
            "prostt5_model_dir",
            str(db_root / "prostt5_fp16"),
        ),
        "prostt5_cnn_ckpt": str(db_root / "prostt5_cnn" / "model.pt"),
        "prostt5_evalue": "1e-3",
        "prostt5_sensitivity": "7.5",
        "prostt5_threads": 16,
        # High-stringency rescue cutoffs for ProstT5-only hits (when DF+GeneCLR+DP all miss)
        "prostt5_rescue_evalue": 1e-12,
        "prostt5_rescue_bits": 150.0,
        "prostt5_rescue_cov": 0.70,
        "prostt5_max_target_hits": 3,
        # Stage 4: MMseqs2-GPU (4 AF3 *_pad databases) + ESMFold2 + Foldseek (Defense-only DB)
        "mmseqs_bin": _which_or_fallback("mmseqs", "mmseqs_bin"),
        "msa_dbs": {
            "bfd": _path_or_fallback(None, "msa_bfd", ""),
            "uniref90": _path_or_fallback(None, "msa_uniref90", ""),
            "uniprot": _path_or_fallback(None, "msa_uniprot", ""),
            "mgy_clusters": _path_or_fallback(None, "msa_mgy", ""),
        },
        "msa_use_gpu": 1,
        "msa_evalue": "0.0001",
        "msa_max_seqs_per_db": 2000,
        "msa_max_total_seqs": 1024,
        "fold_max_len": 1500,
        "fold_num_loops": 3,
        "fold_num_sampling_steps": 50,
        "fold_lm_dropout": 0.3,
        "fold_max_msa_seqs": 512,
        "fold_seed": 0,
        # Folding scope:
        #   "smart" (default): fold ONLY DF/GeneCLR/DP candidates missed by ProstT5 (full uncompromised ESMFold2 + 4-DB MSA)
        #   "full":            fold ALL candidates (including ProstT5 hits & ProstT5-only rescues)
        "fold_mode": "smart",
        "smart_p5_evalue": 1e-5,
        "smart_p5_cov": 0.0,
        "foldseek_bin": _which_or_fallback("foldseek", "foldseek_bin"),
        "defense_foldseek_db": str(db_root / "defense_foldseek_db" / "defense_db"),
        "wiki_metadata_dir": _path_or_fallback(None, "wiki_metadata_dir", ""),
        "wiki_local_pdb_dir": _path_or_fallback(None, "wiki_local_pdb_dir", ""),
        "foldseek_evalue": "0.1",
        # Slurm
        "partition_cpu": "cpu",
        "partition_gpu": "gpu",
        "gres": "gpu:rtx5090:1",
        "resources": {
            "prep": {"cpus": 1, "mem": "4G", "time": "01:00:00"},
            "df": {"cpus": 4, "mem": "8G", "time": "02:00:00"},
            "geneclr": {"cpus": 2, "mem": "16G", "time": "02:00:00"},
            "dp": {"cpus": 2, "mem": "16G", "time": "02:00:00"},
            "prostt5": {"cpus": 4, "mem": "24G", "time": "01:00:00"},
            "integrate": {"cpus": 1, "mem": "4G", "time": "01:00:00"},
            "msa": {"cpus": 12, "mem": "64G", "time": "04:00:00"},
            "fold": {"cpus": 4, "mem": "48G", "time": "12:00:00"},
            "foldseek": {"cpus": 4, "mem": "8G", "time": "01:00:00"},
        },
        # Thresholds
        "dp_strict": 4.0,
        "dp_standard": 2.0,
        "dp_sensitive": 0.0,
        "cluster_gap": 3,
        "adjacent_gap": 2,
    }


DEFAULTS = build_defaults()


def _merge_dict(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k].update(v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None) -> dict:
    """Load merged DefenseHub configuration using layered discovery + overrides."""
    cfg = build_defaults()

    # 1. User-level config (~/.config/defensehub/config.json)
    if not os.environ.get("DEFENSEHUB_IGNORE_USER_CONFIG") and USER_CONFIG_PATH.is_file():
        _merge_dict(cfg, json.loads(USER_CONFIG_PATH.read_text(encoding="utf-8")))

    # 2. Environment-specified config file
    env_cfg = os.environ.get("DEFENSEHUB_CONFIG")
    if env_cfg and Path(env_cfg).is_file():
        _merge_dict(cfg, json.loads(Path(env_cfg).read_text(encoding="utf-8")))

    # 3. Explicit --config path
    if path:
        _merge_dict(cfg, json.loads(Path(path).read_text(encoding="utf-8")))

    # 4. Direct environment variable overrides
    env_db = os.environ.get("DEFENSEHUB_DB_DIR")
    if env_db:
        db_root = Path(env_db).expanduser().resolve()
        cfg["defense_foldseek_db"] = str(db_root / "defense_foldseek_db" / "defense_db")
        cfg["prostt5_cnn_ckpt"] = str(db_root / "prostt5_cnn" / "model.pt")

    env_map = {
        "DEFENSEHUB_PROSTT5_MODEL_DIR": "prostt5_model_dir",
        "DEFENSEHUB_DF_MODELS_DIR": "df_models_dir",
        "DEFENSEHUB_GENECLR_MODELS": "geneclr_models",
        "DEFENSEHUB_ESMFOLD2_ROOT": "esmfold2_root",
        "DEFENSEHUB_FOLD_MODE": "fold_mode",
        "DEFENSEHUB_PYTHON_MAIN": "python_main",
        "DEFENSEHUB_PYTHON_DP": "python_dp",
        "DEFENSEHUB_FOLDSEEK_BIN": "foldseek_bin",
        "DEFENSEHUB_MMSEQS_BIN": "mmseqs_bin",
    }
    for env_key, cfg_key in env_map.items():
        val = os.environ.get(env_key)
        if val:
            cfg[cfg_key] = val

    return cfg
