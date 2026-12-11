"""Per-stage entry points executed inside Slurm jobs (or locally).

Usage: python -m defensehub.stages <prep|df|geneclr|dp|integrate> --workdir DIR [--genome FASTA] [--config JSON]
Layout under WORKDIR:
    prep/  raw/defensefinder  raw/geneclr  raw/defensepredictor  integrated/
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .config import load_config


def stage_prep(a, cfg):
    from .prep import run_prep
    n = run_prep(a.genome, Path(a.workdir) / "prep")
    print(f"[prep] {n} genes", flush=True)


def stage_df(a, cfg):
    w = Path(a.workdir)
    out = w / "raw" / "defensefinder"
    out.mkdir(parents=True, exist_ok=True)
    bindir = tempfile.mkdtemp(prefix="dfbin_")
    os.symlink(cfg["hmmsearch"], Path(bindir) / "hmmsearch")
    env = dict(os.environ, PATH=f"{bindir}:{Path(cfg['defense_finder_bin']).parent}:{os.environ['PATH']}")
    cpus = os.environ.get("SLURM_CPUS_PER_TASK", "8")
    cmd = [cfg["defense_finder_bin"], "run", str(w / "prep" / "proteins.faa"),
           "--db-type", "gembase", "--models-dir", cfg["df_models_dir"],
           "--skip-model-version-check", "-w", cpus, "-o", str(out)]
    if a.antidefense:
        cmd.append("-a")
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
    shutil.rmtree(bindir, ignore_errors=True)
    for kind in ("genes", "systems", "hmmer"):
        src = out / f"proteins_defense_finder_{kind}.tsv"
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy(src, out / f"df_{kind}.tsv")
    (out / "df.done").write_text("ok\n")


def stage_geneclr(a, cfg):
    from .run_geneclr import run_geneclr
    run_geneclr(Path(a.workdir), cfg)


def stage_dp(a, cfg):
    import torch
    from defense_predictor.core import defense_predictor

    w = Path(a.workdir)
    out = w / "raw" / "defensepredictor"
    out.mkdir(parents=True, exist_ok=True)
    gff_path = str(w / "prep" / "genome.gff")
    out_csv = out / "defense_predictor.csv"
    # PyTorch >=2.6 defaults weights_only=True, which blocks argparse.Namespace in fair-esm ESM2 checkpoints.
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([argparse.Namespace])
    print(f"[dp] running defense_predictor on {gff_path}", flush=True)
    out_df, _ = defense_predictor(gff=gff_path)
    out_df.to_csv(out_csv, index=False)
    (out / "dp.done").write_text("ok\n")
    print(f"[dp] scored {len(out_df)} genes -> {out_csv}", flush=True)


def stage_prostt5(a, cfg):
    from .run_prostt5 import run_prostt5_foldseek
    gpu_str = a.gpus or os.environ.get("DEFENSEHUB_GPUS") or ""
    gpus = [x.strip() for x in gpu_str.split(",") if x.strip()] or None
    run_prostt5_foldseek(Path(a.workdir), cfg, gpus=gpus)


def stage_integrate(a, cfg):
    from .integrate import run_integrate
    run_integrate(Path(a.workdir), cfg, sample=a.sample)


def stage_msa(a, cfg):
    from .structure import run_msa
    gpus = [x.strip() for x in a.gpus.split(",") if x.strip()] if a.gpus else None
    run_msa(Path(a.workdir), cfg, gpus=gpus)


def stage_fold(a, cfg):
    from .structure import run_fold
    gpus = [x.strip() for x in a.gpus.split(",") if x.strip()] if a.gpus else None
    run_fold(
        Path(a.workdir),
        cfg,
        gpus=gpus,
        shard_index=a.shard_index,
        num_shards=a.num_shards,
        config_path=a.config,
    )


def stage_foldseek(a, cfg):
    from .structure import run_foldseek
    run_foldseek(Path(a.workdir), cfg, sample=a.sample)


STAGES = {
    "prep": stage_prep,
    "df": stage_df,
    "geneclr": stage_geneclr,
    "dp": stage_dp,
    "prostt5": stage_prostt5,
    "integrate": stage_integrate,
    "msa": stage_msa,
    "fold": stage_fold,
    "foldseek": stage_foldseek,
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workdir", required=True)
    p.add_argument("--genome")
    p.add_argument("--sample", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--antidefense", action="store_true")
    p.add_argument("--gpus", default=None)
    p.add_argument("--fold-mode", choices=("smart", "full"), default=None)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.fold_mode:
        cfg["fold_mode"] = a.fold_mode
        os.environ["DEFENSEHUB_FOLD_MODE"] = a.fold_mode
    STAGES[a.stage](a, cfg)


if __name__ == "__main__":
    main()
