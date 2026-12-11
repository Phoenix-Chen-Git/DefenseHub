"""Command-line interface for DefenseHub."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from . import __version__
from .config import load_config
from .slurm import (
    CORE_STAGES,
    STAGES,
    discover_samples,
    format_status_table,
    get_status_rows,
    run_local_sample,
    submit_sample,
    wait_for_jobs,
    write_submitted_samples_tsv,
)


def _load_cli_config(config_path: str | None) -> tuple[dict, Path | None]:
    cfg_path: Path | None = None
    if config_path is not None:
        cfg_path = Path(config_path).resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
    try:
        cfg = load_config(str(cfg_path) if cfg_path is not None else None)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {cfg_path}: {exc}") from exc
    return cfg, cfg_path


def _parse_stages_arg(raw: str) -> list[str]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("No stages specified in --stages")
    for stage in parts:
        if stage not in STAGES:
            raise ValueError(
                f"Invalid stage {stage!r} in --stages; expected one of {', '.join(STAGES)}"
            )
    return list(dict.fromkeys(parts))


def cmd_submit(
    args: argparse.Namespace,
    *,
    sbatch_runner: Callable[[list[str]], str] | None = None,
    squeue_runner: Callable[[list[str]], str] | None = None,
    sacct_runner: Callable[[list[str]], str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Handle `defensehub submit`."""
    if not args.dry_run and sbatch_runner is None and shutil.which("sbatch") is None:
        raise RuntimeError(
            "`sbatch` not found on PATH (pass --dry-run to generate scripts without Slurm)"
        )

    cfg, cfg_path = _load_cli_config(args.config)
    if args.partition_cpu:
        cfg["partition_cpu"] = args.partition_cpu
    if args.partition_gpu:
        cfg["partition_gpu"] = args.partition_gpu
    if getattr(args, "fold_mode", None):
        cfg["fold_mode"] = args.fold_mode

    samples = discover_samples(input_path=args.input, list_file=args.list)
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    import itertools

    dry_counter = itertools.count(1)
    records: list[dict] = []
    for sample, genome in samples:
        rec = submit_sample(
            sample,
            genome,
            outdir,
            cfg,
            gpu_mode=args.gpu_mode,
            antidefense=args.antidefense,
            include_structure=not args.no_structure,
            force=args.force,
            dry_run=args.dry_run,
            config_path=cfg_path,
            account=args.account,
            sbatch_runner=sbatch_runner,
            dry_counter=dry_counter,
        )
        records.append(rec)

    tsv_path = write_submitted_samples_tsv(outdir, records)
    print(f"Wrote sample manifest: {tsv_path}")

    if args.wait:
        if args.dry_run:
            print("[dry-run] Skipping --wait because no real Slurm jobs were submitted.")
            return 0
        all_ok, _ = wait_for_jobs(
            records,
            squeue_runner=squeue_runner,
            sacct_runner=sacct_runner,
            sleep_fn=sleep_fn,
        )
        return 0 if all_ok else 1

    return 0


def cmd_status(
    args: argparse.Namespace,
    *,
    squeue_runner: Callable[[list[str]], str] | None = None,
    sacct_runner: Callable[[list[str]], str] | None = None,
) -> int:
    """Handle `defensehub status`."""
    rows = get_status_rows(
        args.outdir,
        squeue_runner=squeue_runner,
        sacct_runner=sacct_runner,
    )
    print(format_status_table(rows))
    return 0


def cmd_run_local(
    args: argparse.Namespace,
    *,
    cmd_runner: Callable[..., object] | None = None,
) -> int:
    """Handle `defensehub run-local`."""
    cfg, cfg_path = _load_cli_config(args.config)
    if args.stages is not None:
        stages = _parse_stages_arg(args.stages)
    else:
        stages = list(CORE_STAGES if args.no_structure else STAGES)
    run_local_sample(
        args.input_fasta,
        args.outdir,
        cfg,
        stages=stages,
        antidefense=args.antidefense,
        force=args.force,
        config_path=cfg_path,
        gpus=args.gpus,
        fold_mode=getattr(args, "fold_mode", None),
        cmd_runner=cmd_runner,
    )
    return 0


def cmd_build_defense_db(args: argparse.Namespace) -> int:
    """Handle `defensehub build-defense-db`."""
    from .defense_db import build_defense_foldseek_db

    cfg, _ = _load_cli_config(args.config)
    out_dir = Path(args.outdir) if args.outdir else Path(cfg["defense_foldseek_db"]).parent
    build_defense_foldseek_db(
        out_dir,
        foldseek_bin=cfg["foldseek_bin"],
        wiki_metadata_dir=Path(cfg["wiki_metadata_dir"]) if not args.no_wiki else None,
        local_pdb_dir=Path(cfg["wiki_local_pdb_dir"]) if not args.no_wiki else None,
        extra_dirs=[Path(d) for d in (args.extra_dir or [])],
        download_missing=not args.no_download,
        workers=args.workers,
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Handle `defensehub serve`."""
    from .server import serve_browser

    serve_browser(
        target=Path(args.target) if args.target else None,
        gff=Path(args.gff) if args.gff else None,
        fasta=Path(args.fasta) if args.fasta else None,
        host=args.host,
        port=args.port,
        auto_port=args.auto_port,
    )
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Handle `defensehub batch` (multi-genome local 4-engine cohort runner)."""
    from .batch_local import run_batch
    from .setup_tools import build_manifest_from_dir

    out_root = Path(args.outdir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest TSV not found: {manifest_path}")
    elif args.genomes_dir:
        manifest_path = build_manifest_from_dir(
            args.genomes_dir, out_root / f"{args.prefix}_manifest.tsv"
        )
    else:
        raise ValueError("Provide either --manifest <tsv> or --genomes-dir <dir>.")

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_batch(
        manifest_path,
        out_root,
        gpus=gpus,
        prefix=args.prefix,
        cfg_path=args.config,
    )
    if args.matrix:
        from .matrix import generate_antiplasmid_matrix

        generate_antiplasmid_matrix(out_root, prefix=args.prefix)
    return 0


def cmd_matrix(args: argparse.Namespace) -> int:
    """Handle `defensehub matrix` (Red/Blue Anti-Plasmid Defense Matrix)."""
    from .matrix import generate_antiplasmid_matrix

    res = generate_antiplasmid_matrix(
        args.cohort_dir,
        prefix=args.prefix,
        outdir=args.outdir,
        title=args.title,
        render_static=not args.no_static,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Handle `defensehub doctor`."""
    from .setup_tools import format_doctor_report, run_doctor

    cfg, _ = _load_cli_config(args.config)
    rep = run_doctor(cfg)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_doctor_report(rep))
    return 0 if rep["healthy_core"] else 1


def cmd_download_db(args: argparse.Namespace) -> int:
    """Handle `defensehub download-db`."""
    from .setup_tools import install_db_bundle

    res = install_db_bundle(
        args.dest,
        from_file=args.from_file,
        url=args.url,
        expected_sha256=args.sha256,
        save_config=args.save_config,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_pack_db(args: argparse.Namespace) -> int:
    """Handle `defensehub pack-db` (create minimal distributable DB release archive)."""
    from .setup_tools import pack_db_release

    cfg, _ = _load_cli_config(args.config)
    db_dir = Path(args.db_dir) if args.db_dir else Path(cfg["defense_foldseek_db"]).parent.parent
    res = pack_db_release(db_dir, args.out)
    print(json.dumps(res, indent=2))
    return 0


def cmd_init_config(args: argparse.Namespace) -> int:
    """Handle `defensehub init-config` (write starter config JSON)."""
    from .config import USER_CONFIG_PATH

    cfg, _ = _load_cli_config(args.config)
    dest = Path(args.out).expanduser().resolve() if args.out else USER_CONFIG_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not args.force:
        raise FileExistsError(f"Config already exists: {dest} (pass --force to overwrite)")
    dest.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote DefenseHub config template -> {dest}")
    return 0


def cmd_version(_args: argparse.Namespace) -> int:
    """Handle `defensehub version`."""
    print(f"defensehub {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="defensehub",
        description="Submit and manage DefenseHub Slurm pipelines per genome.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"defensehub {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sub = sub.add_parser(
        "submit",
        help="Generate sbatch scripts and submit per-genome Slurm DAGs.",
    )
    p_sub.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Genome FASTA file or directory of FASTAs (omit when using --list).",
    )
    p_sub.add_argument(
        "-o",
        "--outdir",
        required=True,
        help="Output root directory (creates OUTDIR/<sample>/ workdirs).",
    )
    p_sub.add_argument("--config", default=None, help="Override config JSON path.")
    p_sub.add_argument(
        "--gpu-mode",
        choices=("parallel", "serial"),
        default="parallel",
        help="Run geneclr and dp in parallel (default) or serially (dp after geneclr).",
    )
    p_sub.add_argument(
        "--antidefense",
        action="store_true",
        help="Enable DefenseFinder anti-defense search (-a).",
    )
    p_sub.add_argument(
        "--no-structure",
        action="store_true",
        help="Stop after integrate (skip Stage 4 msa, fold, foldseek).",
    )
    p_sub.add_argument(
        "--fold-mode",
        choices=("smart", "full"),
        default="smart",
        help="ESMFold2 scope: 'smart' (default: fold ONLY DF/GeneCLR/DP candidates missed by ProstT5, full quality) or 'full' (fold all candidates).",
    )
    p_sub.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing .done markers and re-run all stages.",
    )
    p_sub.add_argument(
        "--dry-run",
        action="store_true",
        help="Write sbatch scripts and jobs.json without calling sbatch.",
    )
    p_sub.add_argument(
        "--list",
        default=None,
        help="File listing genome paths (optional 2nd tab column = sample name).",
    )
    p_sub.add_argument(
        "--wait",
        action="store_true",
        help="Poll Slurm until all submitted integrate jobs finish.",
    )
    p_sub.add_argument("--account", default=None, help="Slurm --account override.")
    p_sub.add_argument(
        "--partition-cpu",
        default=None,
        help="Override Slurm CPU partition from config.",
    )
    p_sub.add_argument(
        "--partition-gpu",
        default=None,
        help="Override Slurm GPU partition from config.",
    )
    p_sub.set_defaults(func=cmd_submit)

    p_stat = sub.add_parser(
        "status",
        help="Show Slurm state and done markers for every sample under OUTDIR.",
    )
    p_stat.add_argument("outdir", help="Output root directory passed to submit.")
    p_stat.set_defaults(func=cmd_status)

    p_loc = sub.add_parser(
        "run-local",
        help="Run selected pipeline stages sequentially via subprocess (no Slurm).",
    )
    p_loc.add_argument("input_fasta", help="Input genome FASTA path.")
    p_loc.add_argument("-o", "--outdir", required=True, help="Output root directory.")
    p_loc.add_argument("--config", default=None, help="Override config JSON path.")
    p_loc.add_argument(
        "--antidefense",
        action="store_true",
        help="Enable DefenseFinder anti-defense search (-a).",
    )
    p_loc.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing .done markers and re-run selected stages.",
    )
    p_loc.add_argument(
        "--gpus",
        default="0,1,2,3",
        help="Comma-separated GPU IDs for direct multi-GPU execution without Slurm (default: 0,1,2,3).",
    )
    p_loc.add_argument(
        "--no-structure",
        action="store_true",
        help="Stop after integrate (skip Stage 4 msa, fold, foldseek).",
    )
    p_loc.add_argument(
        "--fold-mode",
        choices=("smart", "full"),
        default="smart",
        help="ESMFold2 scope: 'smart' (default: fold ONLY DF/GeneCLR/DP candidates missed by ProstT5, full quality) or 'full' (fold all candidates).",
    )
    p_loc.add_argument(
        "--stages",
        default=None,
        help="Comma-separated list of stages to run (default: all 8 stages through foldseek).",
    )
    p_loc.set_defaults(func=cmd_run_local)

    p_bdb = sub.add_parser(
        "build-defense-db",
        help="Build or rebuild the Defense-only Foldseek structural database.",
    )
    p_bdb.add_argument("--outdir", default=None, help="Output DB directory (default from config).")
    p_bdb.add_argument("--config", default=None, help="Override config JSON path.")
    p_bdb.add_argument(
        "--extra-dir",
        action="append",
        default=[],
        help="Additional directory of defense .pdb/.cif structures to include (repeatable).",
    )
    p_bdb.add_argument("--no-wiki", action="store_true", help="Exclude DefenseFinder Wiki PDBs.")
    p_bdb.add_argument("--no-download", action="store_true", help="Do not download missing Wiki PDBs.")
    p_bdb.add_argument("--workers", type=int, default=16, help="Download concurrency.")
    p_bdb.set_defaults(func=cmd_build_defense_db)

    p_srv = sub.add_parser(
        "serve",
        help="Start a local HTTP track browser with direct server-side GFF3/FASTA loading.",
    )
    p_srv.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional sample workdir, defense_browser.html, .gff3, or .fna path.",
    )
    p_srv.add_argument("--gff", default=None, help="Preload a GFF3 file from the server.")
    p_srv.add_argument("--fasta", default=None, help="Preload a FASTA file from the server.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_srv.add_argument(
        "--auto-port",
        action="store_true",
        help="Automatically pick the next free port if --port is already in use.",
    )
    p_srv.set_defaults(func=cmd_serve)

    p_bat = sub.add_parser(
        "batch",
        help="Run high-throughput local multi-GPU 4-engine batch discovery (--no-structure) + cohort portal.",
    )
    p_bat.add_argument("--manifest", default=None, help="TSV manifest with sample_id, fasta, and optional metadata.")
    p_bat.add_argument("--genomes-dir", default=None, help="Directory of genome FASTAs (auto-builds manifest).")
    p_bat.add_argument("-o", "--outdir", required=True, help="Cohort output directory.")
    p_bat.add_argument("--prefix", default="cohort", help="Output filename prefix (default: cohort).")
    p_bat.add_argument("--gpus", default="0,1,2,3", help="Comma-separated GPU IDs (default: 0,1,2,3).")
    p_bat.add_argument("--config", default=None, help="Override config JSON path.")
    p_bat.add_argument(
        "--matrix",
        action="store_true",
        help="Also generate Red/Blue Anti-Plasmid matrix (CSV + HTML + PNG/SVG) after cohort atlas.",
    )
    p_bat.set_defaults(func=cmd_batch)

    p_mat = sub.add_parser(
        "matrix",
        help="Generate Red/Blue Anti-Plasmid Defense Matrix (CSV + Interactive HTML + PNG/SVG).",
    )
    p_mat.add_argument("cohort_dir", help="Cohort directory produced by `defensehub batch`.")
    p_mat.add_argument("--prefix", default=None, help="Cohort prefix (auto-detected if omitted).")
    p_mat.add_argument("-o", "--outdir", default=None, help="Output directory (default: cohort_dir).")
    p_mat.add_argument("--title", default=None, help="Custom figure/page title.")
    p_mat.add_argument("--no-static", action="store_true", help="Skip PNG/SVG rendering (write CSV + HTML only).")
    p_mat.set_defaults(func=cmd_matrix)

    p_doc = sub.add_parser(
        "doctor",
        help="Check Python environments, external binaries, GPUs, models, and DefenseStructDB.",
    )
    p_doc.add_argument("--config", default=None, help="Override config JSON path.")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_doc.set_defaults(func=cmd_doctor)

    p_dl = sub.add_parser(
        "download-db",
        help="Install pre-built DefenseStructDB v3 + ProstT5 CNN head from Release URL or local tarball.",
    )
    p_dl.add_argument("--dest", default=None, help="Destination db dir (default: ~/.local/share/defensehub/db).")
    p_dl.add_argument("--from-file", default=None, help="Install offline from a local defensehub-db-v3.tar.gz.")
    p_dl.add_argument("--url", default=None, help="Custom download URL.")
    p_dl.add_argument("--sha256", default=None, help="Expected SHA-256 hex digest.")
    p_dl.add_argument("--save-config", action="store_true", help="Save installed DB paths to ~/.config/defensehub/config.json.")
    p_dl.set_defaults(func=cmd_download_db)

    p_pk = sub.add_parser(
        "pack-db",
        help="Package runtime DefenseStructDB + ProstT5 CNN files into a distributable .tar.gz release asset.",
    )
    p_pk.add_argument("-o", "--out", required=True, help="Output .tar.gz path.")
    p_pk.add_argument("--db-dir", default=None, help="Source db dir (default from config).")
    p_pk.add_argument("--config", default=None, help="Override config JSON path.")
    p_pk.set_defaults(func=cmd_pack_db)

    p_cfg = sub.add_parser(
        "init-config",
        help="Write a starter JSON config file pre-populated with detected local paths.",
    )
    p_cfg.add_argument("-o", "--out", default=None, help="Output JSON path (default: ~/.config/defensehub/config.json).")
    p_cfg.add_argument("--config", default=None, help="Base config JSON to clone.")
    p_cfg.add_argument("--force", action="store_true", help="Overwrite existing config file.")
    p_cfg.set_defaults(func=cmd_init_config)

    p_ver = sub.add_parser("version", help="Print defensehub version.")
    p_ver.set_defaults(func=cmd_version)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(
            f"Error: command failed (exit {exc.returncode}): {' '.join(map(str, exc.cmd))}",
            file=sys.stderr,
        )
        return exc.returncode or 1


if __name__ == "__main__":
    sys.exit(main())
