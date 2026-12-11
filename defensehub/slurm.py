"""Slurm DAG submission, script generation, status inspection, and local execution helpers."""
from __future__ import annotations

import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, TextIO

REPO_ROOT = Path(__file__).resolve().parent.parent

CORE_STAGES: tuple[str, ...] = ("prep", "df", "geneclr", "dp", "prostt5", "integrate")
STRUCTURE_STAGES: tuple[str, ...] = ("msa", "fold", "foldseek")
STAGES: tuple[str, ...] = CORE_STAGES + STRUCTURE_STAGES
GPU_STAGES: frozenset[str] = frozenset({"geneclr", "dp", "prostt5", "msa", "fold"})
FASTA_EXTENSIONS: tuple[str, ...] = (
    ".fna.gz",
    ".fa.gz",
    ".fasta.gz",
    ".fas.gz",
    ".fna",
    ".fa",
    ".fasta",
    ".fas",
)

DONE_MARKERS: dict[str, Path] = {
    "prep": Path("prep") / "prep.done",
    "df": Path("raw") / "defensefinder" / "df.done",
    "geneclr": Path("raw") / "geneclr" / "geneclr.done",
    "dp": Path("raw") / "defensepredictor" / "dp.done",
    "prostt5": Path("prostt5") / "prostt5.done",
    "integrate": Path("integrated") / "integrate.done",
    "msa": Path("structure") / "msa.done",
    "fold": Path("structure") / "fold.done",
    "foldseek": Path("structure") / "foldseek.done",
}

STAGE_DEPS: dict[str, dict[str, tuple[str, ...]]] = {
    "parallel": {
        "prep": (),
        "df": ("prep",),
        "geneclr": ("prep",),
        "dp": ("prep",),
        "prostt5": ("prep",),
        "integrate": ("df", "geneclr", "dp", "prostt5"),
        "msa": ("integrate",),
        "fold": ("msa",),
        "foldseek": ("fold",),
    },
    "serial": {
        "prep": (),
        "df": ("prep",),
        "geneclr": ("prep",),
        "dp": ("prep", "geneclr"),
        "prostt5": ("prep", "dp"),
        "integrate": ("df", "geneclr", "dp", "prostt5"),
        "msa": ("integrate",),
        "fold": ("msa",),
        "foldseek": ("fold",),
    },
}

LIVE_SLURM_STATES: frozenset[str] = frozenset(
    {
        "PENDING",
        "CONFIGURING",
        "RUNNING",
        "COMPLETING",
        "STAGE_OUT",
        "SUSPENDED",
        "RESIZING",
        "SIGNALING",
        "REQUEUE_HOLD",
        "REQUEUED",
    }
)

_SAMPLE_INVALID_RE = re.compile(r"[^A-Za-z0-9._-]")
_QUERY_CHUNK_SIZE = 200


def strip_fasta_ext(filename: str) -> str:
    """Strip recognized FASTA (optionally gzipped) extensions from a filename."""
    lower = filename.lower()
    for ext in FASTA_EXTENSIONS:
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def is_fasta_file(path: Path) -> bool:
    """Return True if path is a regular file with a recognized FASTA extension."""
    lower = path.name.lower()
    return path.is_file() and any(lower.endswith(ext) for ext in FASTA_EXTENSIONS)


def sanitize_sample_name(name: str) -> str:
    """Sanitize a sample name to characters in [A-Za-z0-9._-]."""
    sanitized = _SAMPLE_INVALID_RE.sub("_", name.strip())
    if not sanitized or sanitized in {".", ".."}:
        raise ValueError(f"Invalid sample name after sanitization: {name!r}")
    return sanitized


def _register_sample(
    seen: dict[str, Path],
    samples: list[tuple[str, Path]],
    raw_name: str,
    fasta_path: Path,
) -> None:
    sample = sanitize_sample_name(raw_name)
    resolved = fasta_path.resolve()
    if sample in seen:
        raise ValueError(
            f"Duplicate sample name {sample!r} for {resolved} "
            f"(already assigned to {seen[sample]})"
        )
    seen[sample] = resolved
    samples.append((sample, resolved))


def parse_list_file(list_file: str | Path) -> list[tuple[str, Path]]:
    """Parse a genome list file (one path per line, optional 2nd tab column = sample name)."""
    lp = Path(list_file)
    if not lp.is_file():
        raise FileNotFoundError(f"List file not found: {lp}")

    samples: list[tuple[str, Path]] = []
    seen: dict[str, Path] = {}
    for lineno, raw_line in enumerate(lp.read_text().splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cols = raw_line.split("\t")
        genome_str = cols[0].strip()
        if not genome_str:
            raise ValueError(f"Empty genome path on line {lineno} of {lp}")

        raw_path = Path(genome_str)
        if raw_path.is_absolute():
            candidate = raw_path
        elif raw_path.exists():
            candidate = raw_path
        else:
            candidate = lp.parent / raw_path

        if not candidate.is_file():
            raise FileNotFoundError(
                f"Genome FASTA not found (line {lineno} of {lp}): {genome_str}"
            )

        explicit_sample = cols[1].strip() if len(cols) >= 2 and cols[1].strip() else None
        raw_name = explicit_sample if explicit_sample is not None else strip_fasta_ext(raw_path.name)
        _register_sample(seen, samples, raw_name, candidate)

    if not samples:
        raise ValueError(f"No genome entries found in list file: {lp}")
    return samples


def discover_samples(
    input_path: str | Path | None = None,
    list_file: str | Path | None = None,
) -> list[tuple[str, Path]]:
    """Discover (sample_name, resolved_fasta_path) pairs from INPUT or --list FILE."""
    if input_path is not None and list_file is not None:
        raise ValueError("Specify either INPUT or --list FILE, not both")
    if input_path is None and list_file is None:
        raise ValueError("Either INPUT or --list FILE must be provided")
    if list_file is not None:
        return parse_list_file(list_file)

    ip = Path(input_path)  # type: ignore[arg-type]
    if not ip.exists():
        raise FileNotFoundError(f"Input path not found: {ip}")

    samples: list[tuple[str, Path]] = []
    seen: dict[str, Path] = {}
    if ip.is_file():
        if not is_fasta_file(ip):
            raise ValueError(
                f"Unsupported FASTA extension for {ip.name}; "
                f"expected one of: {', '.join(FASTA_EXTENSIONS)}"
            )
        _register_sample(seen, samples, strip_fasta_ext(ip.name), ip)
        return samples

    if ip.is_dir():
        for entry in sorted(ip.iterdir(), key=lambda p: p.name):
            if is_fasta_file(entry):
                _register_sample(seen, samples, strip_fasta_ext(entry.name), entry)
        if not samples:
            raise ValueError(f"No genome FASTA files found in directory: {ip}")
        return samples

    raise ValueError(f"Input path is neither a file nor a directory: {ip}")


def ensure_sample_dirs(workdir: Path) -> None:
    """Create the standard per-sample directory layout under workdir."""
    for rel in (
        Path("prep"),
        Path("raw") / "defensefinder",
        Path("raw") / "geneclr",
        Path("raw") / "defensepredictor",
        Path("integrated"),
        Path("structure") / "msa",
        Path("structure") / "cifs",
        Path("logs"),
        Path("slurm"),
    ):
        (workdir / rel).mkdir(parents=True, exist_ok=True)


def stage_done_path(workdir: Path, stage: str) -> Path:
    """Return the path to a stage's done marker under workdir."""
    if stage not in DONE_MARKERS:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {', '.join(STAGES)}")
    return workdir / DONE_MARKERS[stage]


def is_stage_done(workdir: Path, stage: str) -> bool:
    """Return True if the done marker for stage exists under workdir."""
    return stage_done_path(workdir, stage).is_file()


def build_stage_command(
    stage: str,
    workdir: Path,
    cfg: dict,
    *,
    genome: Path | None = None,
    sample: str | None = None,
    config_path: Path | None = None,
    antidefense: bool = False,
) -> list[str]:
    """Build the argv list to run a single defensehub.stages step."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {', '.join(STAGES)}")

    if stage == "dp":
        python_bin = cfg["python_dp"]
    elif stage == "fold":
        python_bin = cfg["python_esmfold2"]
    else:
        python_bin = cfg["python_main"]
    cmd = [
        str(python_bin),
        "-m",
        "defensehub.stages",
        stage,
        "--workdir",
        str(workdir),
    ]
    if stage == "prep":
        if genome is None:
            raise ValueError("genome path is required for stage 'prep'")
        cmd.extend(["--genome", str(Path(genome).resolve())])
    if stage in ("integrate", "foldseek") and sample:
        cmd.extend(["--sample", sample])
    if config_path is not None:
        cmd.extend(["--config", str(Path(config_path).resolve())])
    if stage == "df" and antidefense:
        cmd.append("--antidefense")
    return cmd


def build_sbatch_script(
    stage: str,
    sample: str,
    workdir: str | Path,
    cfg: dict,
    *,
    genome: str | Path | None = None,
    config_path: str | Path | None = None,
    antidefense: bool = False,
    account: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Build the full .sbatch script contents for one stage of one sample."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {', '.join(STAGES)}")

    workdir_path = Path(workdir).resolve()
    repo_path = Path(repo_root).resolve()
    res = cfg["resources"][stage]
    is_gpu = stage in GPU_STAGES
    partition = cfg["partition_gpu"] if is_gpu else cfg["partition_cpu"]
    effective_account = account if account is not None else cfg.get("account")

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=dh_{stage}_{sample}",
        f"#SBATCH --partition={partition}",
    ]
    if effective_account:
        lines.append(f"#SBATCH --account={effective_account}")
    lines.extend(
        [
            f"#SBATCH --cpus-per-task={res['cpus']}",
            f"#SBATCH --mem={res['mem']}",
            f"#SBATCH --time={res['time']}",
        ]
    )
    if is_gpu and cfg.get("gres"):
        lines.append(f"#SBATCH --gres={cfg['gres']}")
    lines.extend(
        [
            f"#SBATCH --output={workdir_path / 'logs' / f'{stage}_%j.out'}",
            f"#SBATCH --error={workdir_path / 'logs' / f'{stage}_%j.err'}",
            "",
            "set -euo pipefail",
            'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"',
        ]
    )
    if is_gpu:
        lines.extend(
            [
                "export HF_HUB_OFFLINE=1",
                "export TRANSFORMERS_OFFLINE=1",
                "export TOKENIZERS_PARALLELISM=false",
            ]
        )
    if stage == "fold":
        esm_root = Path(cfg.get("esmfold2_root", "/opt/esmfold2"))
        lines.extend(
            [
                f"export HF_HOME={shlex.quote(str(esm_root / 'hf-cache'))}",
                f"export HF_HUB_CACHE={shlex.quote(str(esm_root / 'hf-cache' / 'hub'))}",
            ]
        )

    cmd = build_stage_command(
        stage,
        workdir_path,
        cfg,
        genome=Path(genome).resolve() if genome is not None else None,
        sample=sample,
        config_path=Path(config_path).resolve() if config_path is not None else None,
        antidefense=antidefense,
    )
    cmd_str = " ".join(shlex.quote(part) for part in cmd)
    lines.extend(
        [
            "",
            f"cd {shlex.quote(str(repo_path))}",
            f"PYTHONPATH={shlex.quote(str(repo_path))} {cmd_str}",
            "",
        ]
    )
    return "\n".join(lines)


def parse_sbatch_job_id(output: str) -> str:
    """Extract the Slurm job ID from `sbatch --parsable` output."""
    text = output.strip()
    if not text:
        raise ValueError("Empty output from sbatch --parsable")
    last_line = text.splitlines()[-1].strip()
    job_id = last_line.split(";", 1)[0].strip()
    if not job_id:
        raise ValueError(f"Unable to parse job ID from sbatch output: {output!r}")
    return job_id


def default_sbatch_runner(cmd: list[str]) -> str:
    """Execute `sbatch` via subprocess and return parsed job ID."""
    try:
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("`sbatch` executable not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(
            f"sbatch failed (exit {exc.returncode}) for command {' '.join(cmd)}: {detail}"
        ) from exc
    return parse_sbatch_job_id(res.stdout)


def submit_sample(
    sample: str,
    genome: str | Path,
    outdir: str | Path,
    cfg: dict,
    *,
    gpu_mode: str = "parallel",
    antidefense: bool = False,
    include_structure: bool = True,
    force: bool = False,
    dry_run: bool = False,
    config_path: str | Path | None = None,
    account: str | None = None,
    sbatch_runner: Callable[[list[str]], str] | None = None,
    dry_counter: Iterable[int] | None = None,
    stream: TextIO | None = None,
) -> dict:
    """Write Slurm scripts and submit (or dry-run) the per-genome stage DAG."""
    if gpu_mode not in STAGE_DEPS:
        raise ValueError(f"Invalid gpu_mode {gpu_mode!r}: expected 'parallel' or 'serial'")

    active_stages = STAGES if include_structure else CORE_STAGES
    terminal_stage = active_stages[-1]

    out_stream = stream if stream is not None else sys.stdout
    sample_name = sanitize_sample_name(sample)
    genome_abs = Path(genome).resolve()
    if not genome_abs.is_file():
        raise FileNotFoundError(f"Genome FASTA not found: {genome_abs}")

    outdir_abs = Path(outdir).resolve()
    workdir = outdir_abs / sample_name
    cfg_abs = Path(config_path).resolve() if config_path is not None else None

    if not force and is_stage_done(workdir, terminal_stage):
        print(
            f"[skip] {sample_name}: {DONE_MARKERS[terminal_stage]} exists (use --force to re-run)",
            file=out_stream,
        )
        existing_ids: dict[str, str | None] = {s: None for s in active_stages}
        jobs_file = workdir / "slurm" / "jobs.json"
        if jobs_file.is_file():
            try:
                loaded = json.loads(jobs_file.read_text())
                if isinstance(loaded.get("job_ids"), dict):
                    for s in active_stages:
                        existing_ids[s] = loaded["job_ids"].get(s)
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "sample": sample_name,
            "genome": str(genome_abs),
            "workdir": str(workdir),
            "job_ids": existing_ids,
            "submitted_at": None,
            "gpu_mode": gpu_mode,
            "include_structure": include_structure,
            "dry_run": dry_run,
            "skipped": True,
        }

    ensure_sample_dirs(workdir)
    if force and not dry_run:
        for st in active_stages:
            stage_done_path(workdir, st).unlink(missing_ok=True)

    runner = sbatch_runner if sbatch_runner is not None else default_sbatch_runner
    counter = iter(dry_counter) if dry_counter is not None else itertools.count(1)
    dep_map = STAGE_DEPS[gpu_mode]
    job_ids: dict[str, str | None] = {}

    for stage in active_stages:
        if not force and is_stage_done(workdir, stage):
            job_ids[stage] = None
            print(
                f"[skip] {sample_name}/{stage}: {DONE_MARKERS[stage]} exists",
                file=out_stream,
            )
            continue

        script_text = build_sbatch_script(
            stage,
            sample_name,
            workdir,
            cfg,
            genome=genome_abs if stage == "prep" else None,
            config_path=cfg_abs,
            antidefense=antidefense,
            account=account,
        )
        script_path = workdir / "slurm" / f"{stage}.sbatch"
        script_path.write_text(script_text)
        script_path.chmod(0o755)

        dep_ids = [job_ids[up] for up in dep_map[stage] if job_ids.get(up) is not None]
        sbatch_cmd = ["sbatch", "--parsable"]
        if dep_ids:
            sbatch_cmd.append(f"--dependency=afterok:{':'.join(dep_ids)}")
            sbatch_cmd.append("--kill-on-invalid-dep=yes")
        sbatch_cmd.append(str(script_path))

        if dry_run:
            jid = f"DRY{next(counter)}"
            print(
                f"[dry-run] {sample_name}/{stage} -> {jid}: {' '.join(sbatch_cmd)}",
                file=out_stream,
            )
        else:
            jid = parse_sbatch_job_id(str(runner(sbatch_cmd)))
            print(f"[submit] {sample_name}/{stage} -> {jid}", file=out_stream)

        job_ids[stage] = jid

    submitted_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    jobs_payload = {
        "sample": sample_name,
        "genome": str(genome_abs),
        "job_ids": job_ids,
        "submitted_at": submitted_at,
        "gpu_mode": gpu_mode,
        "include_structure": include_structure,
        "dry_run": dry_run,
    }
    (workdir / "slurm" / "jobs.json").write_text(json.dumps(jobs_payload, indent=2) + "\n")

    return {
        "sample": sample_name,
        "genome": str(genome_abs),
        "workdir": str(workdir),
        "job_ids": job_ids,
        "submitted_at": submitted_at,
        "gpu_mode": gpu_mode,
        "include_structure": include_structure,
        "dry_run": dry_run,
        "skipped": False,
    }


def write_submitted_samples_tsv(outdir: Path, records: list[dict]) -> Path:
    """Write OUTDIR/submitted_samples.tsv summarizing sample submissions."""
    outdir.mkdir(parents=True, exist_ok=True)
    tsv_path = outdir / "submitted_samples.tsv"
    lines = ["sample\tgenome\tworkdir\tjob_ids"]
    for rec in records:
        if rec.get("skipped"):
            jobs_col = "skipped"
        else:
            stage_list = STAGES if rec.get("include_structure", True) else CORE_STAGES
            parts = [f"{s}={rec['job_ids'].get(s) or '-'}" for s in stage_list]
            jobs_col = ",".join(parts)
        lines.append(f"{rec['sample']}\t{rec['genome']}\t{rec['workdir']}\t{jobs_col}")
    tsv_path.write_text("\n".join(lines) + "\n")
    return tsv_path


def _run_slurm_query(cmd: list[str]) -> str:
    """Run a Slurm read-only query command, returning stdout or '' on failure/missing binary."""
    try:
        res = subprocess.run(cmd, check=False, text=True, capture_output=True)
    except FileNotFoundError:
        return ""
    if res.returncode != 0:
        return ""
    return res.stdout


def default_squeue_runner(cmd: list[str]) -> str:
    """Execute squeue query command and return stdout (or '' if unavailable/empty)."""
    return _run_slurm_query(cmd)


def default_sacct_runner(cmd: list[str]) -> str:
    """Execute sacct query command and return stdout (or '' if unavailable/missing)."""
    return _run_slurm_query(cmd)


def _chunked(items: list[str], size: int = _QUERY_CHUNK_SIZE) -> Iterable[list[str]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def query_squeue_details(
    job_ids: list[str],
    *,
    squeue_runner: Callable[[list[str]], str] | None = None,
) -> dict[str, dict[str, str]]:
    """Query live job states and pending reasons via `squeue -h -j ids -o "%i|%T|%r"`."""
    unique_ids = list(dict.fromkeys(jid for jid in job_ids if jid))
    if not unique_ids:
        return {}
    runner = squeue_runner if squeue_runner is not None else default_squeue_runner
    details: dict[str, dict[str, str]] = {}
    for chunk in _chunked(unique_ids):
        cmd = ["squeue", "-h", "-j", ",".join(chunk), "-o", "%i|%T|%r"]
        out = runner(cmd)
        for line in out.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if "|" in stripped:
                cols = stripped.split("|", 2)
                if len(cols) >= 2:
                    jid = cols[0].strip()
                    state = cols[1].strip()
                    reason = cols[2].strip() if len(cols) >= 3 else ""
                    details[jid] = {"state": state, "reason": reason}
            else:
                parts = stripped.split(None, 2)
                if len(parts) >= 2:
                    jid = parts[0].strip()
                    state = parts[1].strip()
                    reason = parts[2].strip() if len(parts) >= 3 else ""
                    details[jid] = {"state": state, "reason": reason}
    return details


def query_squeue(
    job_ids: list[str],
    *,
    squeue_runner: Callable[[list[str]], str] | None = None,
) -> dict[str, str]:
    """Query live job states via `squeue`."""
    details = query_squeue_details(job_ids, squeue_runner=squeue_runner)
    return {jid: info["state"] for jid, info in details.items()}


def query_sacct(
    job_ids: list[str],
    *,
    sacct_runner: Callable[[list[str]], str] | None = None,
) -> dict[str, dict[str, str]]:
    """Query completed/historical job states via `sacct -n -P -j ids --format=JobID,State,ExitCode,Elapsed`."""
    unique_ids = list(dict.fromkeys(jid for jid in job_ids if jid))
    if not unique_ids:
        return {}
    runner = sacct_runner if sacct_runner is not None else default_sacct_runner
    records: dict[str, dict[str, str]] = {}
    for chunk in _chunked(unique_ids):
        cmd = [
            "sacct",
            "-n",
            "-P",
            "-j",
            ",".join(chunk),
            "--format=JobID,State,ExitCode,Elapsed",
        ]
        out = runner(cmd)
        for line in out.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            cols = stripped.split("|")
            if len(cols) < 2:
                continue
            jid = cols[0].strip()
            if not jid or "." in jid:
                # Ignore step rows such as <jobid>.batch or <jobid>.extern
                continue
            state = cols[1].strip()
            exit_code = cols[2].strip() if len(cols) >= 3 else ""
            elapsed = cols[3].strip() if len(cols) >= 4 else ""
            records[jid] = {
                "state": state,
                "exit_code": exit_code,
                "elapsed": elapsed,
            }
    return records


def _normalize_slurm_state(state: str) -> str:
    """Normalize Slurm state strings such as 'CANCELLED by 1000' -> 'CANCELLED'."""
    token = state.strip().split()[0] if state.strip() else ""
    return token.upper()


def collect_sample_jobs(outdir: str | Path) -> list[dict]:
    """Load all OUTDIR/*/slurm/jobs.json files sorted by sample directory."""
    root = Path(outdir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Output directory not found: {root}")
    entries: list[dict] = []
    for jobs_path in sorted(root.glob("*/slurm/jobs.json")):
        data = json.loads(jobs_path.read_text())
        workdir = jobs_path.parent.parent
        data.setdefault("sample", workdir.name)
        data["workdir"] = str(workdir)
        entries.append(data)
    return entries


def get_status_rows(
    outdir: str | Path,
    *,
    squeue_runner: Callable[[list[str]], str] | None = None,
    sacct_runner: Callable[[list[str]], str] | None = None,
) -> list[dict]:
    """Build per-(sample, stage) status rows combining squeue, sacct, and done markers."""
    samples = collect_sample_jobs(outdir)
    all_job_ids: list[str] = []
    for entry in samples:
        job_ids = entry.get("job_ids") or {}
        for stage in STAGES:
            jid = job_ids.get(stage)
            if jid:
                all_job_ids.append(str(jid))

    live = query_squeue_details(all_job_ids, squeue_runner=squeue_runner)
    missing = [jid for jid in all_job_ids if jid not in live]
    acct = query_sacct(missing, sacct_runner=sacct_runner)

    rows: list[dict] = []
    for entry in samples:
        sample = entry["sample"]
        workdir = Path(entry["workdir"])
        job_ids = entry.get("job_ids") or {}
        stage_list = STAGES if entry.get("include_structure", any(s in job_ids for s in STRUCTURE_STAGES)) else CORE_STAGES
        for stage in stage_list:
            jid = job_ids.get(stage)
            done = is_stage_done(workdir, stage)
            exit_code = "-"
            elapsed = "-"
            reason = "-"
            if jid is None:
                state = "SKIPPED" if done else "NOT_RUN"
                jid_str = "-"
            else:
                jid_str = str(jid)
                if jid_str in live:
                    state = live[jid_str]["state"]
                    raw_reason = live[jid_str].get("reason", "").strip()
                    if raw_reason and raw_reason.lower() != "none":
                        reason = raw_reason
                elif jid_str in acct:
                    state = _normalize_slurm_state(acct[jid_str]["state"]) or "UNKNOWN"
                    exit_code = acct[jid_str].get("exit_code") or "-"
                    elapsed = acct[jid_str].get("elapsed") or "-"
                else:
                    state = "DONE" if done else "UNKNOWN"
            rows.append(
                {
                    "sample": sample,
                    "stage": stage,
                    "job_id": jid_str,
                    "state": state,
                    "reason": reason,
                    "exit_code": exit_code,
                    "elapsed": elapsed,
                    "done": done,
                }
            )
    return rows


def format_status_table(rows: list[dict]) -> str:
    """Format status rows as a compact aligned table."""
    if not rows:
        return "No submitted samples found."

    headers = ("SAMPLE", "STAGE", "JOB_ID", "STATE", "REASON", "EXIT", "ELAPSED", "DONE")
    table_rows = [
        (
            r["sample"],
            r["stage"],
            r["job_id"],
            r["state"],
            r.get("reason", "-"),
            r["exit_code"],
            r["elapsed"],
            "yes" if r["done"] else "no",
        )
        for r in rows
    ]
    widths = [
        max(len(h), *(len(row[i]) for row in table_rows))
        for i, h in enumerate(headers)
    ]

    def _fmt(vals: tuple[str, ...]) -> str:
        return "  ".join(val.ljust(widths[i]) for i, val in enumerate(vals))

    lines = [_fmt(headers), _fmt(tuple("-" * w for w in widths))]
    lines.extend(_fmt(row) for row in table_rows)

    samples_seen: dict[str, str] = {}
    for r in rows:
        samples_seen[r["sample"]] = r["stage"]
    n_samples = len(samples_seen)
    n_complete = sum(
        1 for s, last_stage in samples_seen.items()
        if any(r["sample"] == s and r["stage"] == last_stage and r["done"] for r in rows)
    )
    lines.append(f"\nSamples complete: {n_complete}/{n_samples}")
    return "\n".join(lines)


def _terminal_stage_for_record(rec: dict) -> str:
    job_ids = rec.get("job_ids") or {}
    if rec.get("include_structure") is False:
        return "integrate"
    if rec.get("include_structure") is True or any(s in job_ids for s in STRUCTURE_STAGES):
        return "foldseek"
    return "integrate"


def wait_for_jobs(
    records: list[dict],
    *,
    poll_interval: float = 30.0,
    squeue_runner: Callable[[list[str]], str] | None = None,
    sacct_runner: Callable[[list[str]], str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    stream: TextIO | None = None,
) -> tuple[bool, list[dict]]:
    """Poll squeue/sacct until all submitted terminal jobs leave the queue."""
    out_stream = stream if stream is not None else sys.stdout
    terminal_ids = [
        str(rec["job_ids"][_terminal_stage_for_record(rec)])
        for rec in records
        if not rec.get("skipped")
        and rec.get("job_ids")
        and rec["job_ids"].get(_terminal_stage_for_record(rec))
    ]

    while terminal_ids:
        live = query_squeue(terminal_ids, squeue_runner=squeue_runner)
        still_active = [
            jid
            for jid in terminal_ids
            if jid in live and _normalize_slurm_state(live[jid]) in LIVE_SLURM_STATES
        ]
        if not still_active:
            break
        print(
            f"[wait] {len(still_active)}/{len(terminal_ids)} pipeline(s) still in queue...",
            file=out_stream,
            flush=True,
        )
        sleep_fn(poll_interval)

    all_ids = [
        str(jid)
        for rec in records
        if not rec.get("skipped")
        for jid in (rec.get("job_ids") or {}).values()
        if jid
    ]
    acct = query_sacct(all_ids, sacct_runner=sacct_runner)

    summaries: list[dict] = []
    any_failed = False
    for rec in records:
        sample = rec["sample"]
        workdir = Path(rec["workdir"])
        term_stage = _terminal_stage_for_record(rec)
        active_stages = STAGES if term_stage == "foldseek" else CORE_STAGES
        done_exists = is_stage_done(workdir, term_stage)
        if rec.get("skipped"):
            stage_states = {s: ("SKIPPED" if is_stage_done(workdir, s) else "NOT_RUN") for s in active_stages}
            sample_failed = not done_exists
            if sample_failed:
                any_failed = True
            print(
                f"[final] {sample}: {term_stage}.done={'yes' if done_exists else 'no'} (skipped)",
                file=out_stream,
            )
            summaries.append(
                {
                    "sample": sample,
                    "integrate_done": is_stage_done(workdir, "integrate"),
                    "terminal_done": done_exists,
                    "stage_states": stage_states,
                    "failed": sample_failed,
                }
            )
            continue
        stage_states = {}
        stage_failed = False

        for stage in active_stages:
            jid = (rec.get("job_ids") or {}).get(stage)
            if not jid:
                stage_states[stage] = "SKIPPED" if is_stage_done(workdir, stage) else "NOT_RUN"
            elif str(jid) in acct:
                norm = _normalize_slurm_state(acct[str(jid)]["state"]) or "UNKNOWN"
                stage_states[stage] = norm
                if norm != "COMPLETED":
                    stage_failed = True
            else:
                stage_states[stage] = "DONE" if is_stage_done(workdir, stage) else "UNKNOWN"

        term_jid = (rec.get("job_ids") or {}).get(term_stage)
        term_norm = (
            _normalize_slurm_state(acct[str(term_jid)]["state"])
            if term_jid and str(term_jid) in acct
            else None
        )
        sample_failed = (not done_exists) or (
            term_norm is not None and term_norm != "COMPLETED"
        ) or stage_failed

        if sample_failed:
            any_failed = True

        state_summary = " ".join(f"{s}={stage_states[s]}" for s in active_stages)
        print(
            f"[final] {sample}: {term_stage}.done={'yes' if done_exists else 'no'} {state_summary}",
            file=out_stream,
        )
        summaries.append(
            {
                "sample": sample,
                "integrate_done": is_stage_done(workdir, "integrate"),
                "terminal_done": done_exists,
                "stage_states": stage_states,
                "failed": sample_failed,
            }
        )

    return (not any_failed), summaries


def run_local_sample(
    fasta_path: str | Path,
    outdir: str | Path,
    cfg: dict,
    *,
    stages: Iterable[str] = STAGES,
    antidefense: bool = False,
    force: bool = False,
    config_path: str | Path | None = None,
    gpus: str | None = None,
    fold_mode: str | None = None,
    cmd_runner: Callable[..., object] | None = None,
    stream: TextIO | None = None,
) -> Path:
    """Run selected stages directly without Slurm (supports multi-GPU parallelism via `gpus`)."""
    import concurrent.futures

    out_stream = stream if stream is not None else sys.stdout
    fp = Path(fasta_path)
    if not fp.is_file():
        raise FileNotFoundError(f"Input FASTA not found: {fp}")
    if not is_fasta_file(fp):
        raise ValueError(
            f"Unsupported FASTA extension for {fp.name}; "
            f"expected one of: {', '.join(FASTA_EXTENSIONS)}"
        )

    selected = list(dict.fromkeys(stages))
    for st in selected:
        if st not in STAGES:
            raise ValueError(f"Unknown stage {st!r}; expected one of {', '.join(STAGES)}")
    if not selected:
        raise ValueError("No stages selected to run")

    gpu_list = [g.strip() for g in (gpus or "0,1,2,3").split(",") if g.strip()]
    sample = sanitize_sample_name(strip_fasta_ext(fp.name))
    genome_abs = fp.resolve()
    workdir = Path(outdir).resolve() / sample
    cfg_abs = Path(config_path).resolve() if config_path is not None else None
    ensure_sample_dirs(workdir)

    runner = cmd_runner if cmd_runner is not None else subprocess.run

    def _run_one(stage: str, gpu_override: str | None = None) -> None:
        done_file = stage_done_path(workdir, stage)
        if not force and done_file.is_file():
            print(
                f"[skip] {sample}/{stage}: {DONE_MARKERS[stage]} exists",
                file=out_stream,
            )
            return
        if force and done_file.exists():
            done_file.unlink()

        cmd = build_stage_command(
            stage,
            workdir,
            cfg,
            genome=genome_abs if stage == "prep" else None,
            sample=sample,
            config_path=cfg_abs,
            antidefense=antidefense,
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        if stage in GPU_STAGES:
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
        if stage in ("msa", "fold"):
            env["DEFENSEHUB_GPUS"] = ",".join(gpu_list)
            if fold_mode:
                env["DEFENSEHUB_FOLD_MODE"] = fold_mode
        elif stage == "prostt5":
            env["DEFENSEHUB_GPUS"] = gpu_override if gpu_override is not None else ",".join(gpu_list)
        elif gpu_override is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu_override

        print(f"[run-local] {sample}/{stage}: {' '.join(cmd)}", file=out_stream, flush=True)
        runner(cmd, cwd=str(REPO_ROOT), env=env, check=True)

    # When using default subprocess runner with >=2 GPUs, run Stage 2 (df, geneclr, dp, prostt5) in parallel!
    stage2_set = {"df", "geneclr", "dp", "prostt5"}
    i = 0
    while i < len(selected):
        st = selected[i]
        if (
            cmd_runner is None
            and len(gpu_list) >= 2
            and st in stage2_set
        ):
            batch: list[str] = []
            while i < len(selected) and selected[i] in stage2_set:
                batch.append(selected[i])
                i += 1
            if len(batch) > 1:
                p5_gpus = ",".join(gpu_list[2:]) if len(gpu_list) >= 3 else gpu_list[-1]
                gpu_assign = {
                    "geneclr": gpu_list[0],
                    "dp": gpu_list[1 % len(gpu_list)],
                    "prostt5": p5_gpus,
                    "df": None,
                }
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as ex:
                    futs = [ex.submit(_run_one, s, gpu_assign.get(s)) for s in batch]
                    for fut in futs:
                        fut.result()
                continue
            _run_one(batch[0], gpu_list[0] if batch[0] in GPU_STAGES else None)
            continue

        _run_one(st, gpu_list[0] if st in ("geneclr", "dp") else None)
        i += 1

    return workdir
