"""Unit tests for defensehub.slurm and defensehub.cli (no real Slurm calls)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from defensehub import __version__
from defensehub.cli import main as cli_main
from defensehub.config import load_config
from defensehub.slurm import (
    REPO_ROOT,
    STAGES,
    build_sbatch_script,
    discover_samples,
    format_status_table,
    get_status_rows,
    parse_list_file,
    parse_sbatch_job_id,
    run_local_sample,
    sanitize_sample_name,
    strip_fasta_ext,
    submit_sample,
    wait_for_jobs,
)


def _touch(path: Path, text: str = ">contig1\nACGT\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class TestSampleDiscoveryAndList(unittest.TestCase):
    def test_strip_extensions_and_sanitize(self):
        for ext in (".fna", ".fa", ".fasta", ".fas", ".fna.gz", ".fa.gz", ".fasta.gz"):
            self.assertEqual(strip_fasta_ext(f"strain_A.1{ext}"), "strain_A.1")
        self.assertEqual(strip_fasta_ext("GENOME.FNA.GZ"), "GENOME")
        self.assertEqual(sanitize_sample_name("E. coli (K-12)/v1"), "E._coli__K-12__v1")
        with self.assertRaises(ValueError):
            sanitize_sample_name("..")
        with self.assertRaises(ValueError):
            sanitize_sample_name("   ")

    def test_directory_discovery_non_recursive_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "b_strain.fa.gz")
            _touch(root / "a_strain.fna")
            _touch(root / "notes.txt", "ignore me")
            _touch(root / "nested" / "c_strain.fasta")

            found = discover_samples(input_path=root)
            self.assertEqual([s for s, _ in found], ["a_strain", "b_strain"])
            self.assertTrue(all(p.is_absolute() for _, p in found))

            # Same stem with different extension should raise duplicate error
            _touch(root / "a_strain.fasta")
            with self.assertRaises(ValueError) as ctx:
                discover_samples(input_path=root)
            self.assertIn("Duplicate sample name", str(ctx.exception))

    def test_single_file_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fna = _touch(root / "IHE3034_genomic.fna")
            found = discover_samples(input_path=fna)
            self.assertEqual(found, [("IHE3034_genomic", fna.resolve())])

            bad = _touch(root / "bad.tsv", "x\ty\n")
            with self.assertRaises(ValueError):
                discover_samples(input_path=bad)
            with self.assertRaises(FileNotFoundError):
                discover_samples(input_path=root / "missing.fna")
            with self.assertRaises(ValueError):
                discover_samples(input_path=fna, list_file=bad)

    def test_list_file_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g1 = _touch(root / "genomes" / "g1.fna.gz")
            g2 = _touch(root / "genomes" / "g2.fasta")
            lst = root / "samples.tsv"
            lst.write_text(
                "# header comment\n"
                "\n"
                f"{g1}\n"
                "genomes/g2.fasta\tcustom sample/2\n"
            )
            found = parse_list_file(lst)
            self.assertEqual(
                found,
                [
                    ("g1", g1.resolve()),
                    ("custom_sample_2", g2.resolve()),
                ],
            )

            # Duplicate explicit sample names fail
            lst.write_text(f"{g1}\tdup\n{g2}\tdup\n")
            with self.assertRaises(ValueError):
                parse_list_file(lst)


class TestSbatchScriptsAndDag(unittest.TestCase):
    def test_build_sbatch_script_cpu_and_gpu(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "IHE3034"
            genome = Path(tmp) / "IHE3034.fna"
            cfg_file = Path(tmp) / "custom.json"

            prep_script = build_sbatch_script(
                "prep",
                "IHE3034",
                workdir,
                cfg,
                genome=genome,
                config_path=cfg_file,
                account="bio_acct",
            )
            self.assertIn("#SBATCH --job-name=dh_prep_IHE3034", prep_script)
            self.assertIn("#SBATCH --partition=cpu", prep_script)
            self.assertIn("#SBATCH --account=bio_acct", prep_script)
            prep_res = cfg["resources"]["prep"]
            self.assertIn(f"#SBATCH --cpus-per-task={prep_res['cpus']}", prep_script)
            self.assertIn(f"#SBATCH --mem={prep_res['mem']}", prep_script)
            self.assertIn(f"#SBATCH --time={prep_res['time']}", prep_script)
            self.assertIn('export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"', prep_script)
            self.assertNotIn("--gres=", prep_script)
            self.assertNotIn("HF_HUB_OFFLINE", prep_script)
            self.assertIn(f"#SBATCH --output={workdir.resolve() / 'logs' / 'prep_%j.out'}", prep_script)
            self.assertIn(f"#SBATCH --error={workdir.resolve() / 'logs' / 'prep_%j.err'}", prep_script)
            self.assertIn("set -euo pipefail", prep_script)
            self.assertIn(f"cd {REPO_ROOT}", prep_script)
            self.assertIn(
                f"PYTHONPATH={REPO_ROOT} {cfg['python_main']} -m defensehub.stages prep "
                f"--workdir {workdir.resolve()} --genome {genome.resolve()} "
                f"--config {cfg_file.resolve()}",
                prep_script,
            )

            df_script = build_sbatch_script(
                "df",
                "IHE3034",
                workdir,
                cfg,
                antidefense=True,
            )
            self.assertIn("--antidefense", df_script)
            self.assertNotIn("--config", df_script)

            dp_script = build_sbatch_script("dp", "IHE3034", workdir, cfg)
            self.assertIn("#SBATCH --partition=gpu", dp_script)
            self.assertIn(f"#SBATCH --gres={cfg['gres']}", dp_script)
            self.assertIn("export HF_HUB_OFFLINE=1", dp_script)
            self.assertIn("export TRANSFORMERS_OFFLINE=1", dp_script)
            self.assertIn("export TOKENIZERS_PARALLELISM=false", dp_script)
            self.assertIn(f"{cfg['python_dp']} -m defensehub.stages dp", dp_script)

    def test_parallel_and_serial_dependencies(self):
        cfg = load_config()
        for mode in ("parallel", "serial"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                genome = _touch(root / "ecoli.fna")
                outdir = root / "out"

                calls: list[list[str]] = []
                seq = iter(range(101, 120))

                def fake_sbatch(cmd: list[str]) -> str:
                    calls.append(cmd)
                    return f"{next(seq)};cluster01\n"

                rec = submit_sample(
                    "ecoli",
                    genome,
                    outdir,
                    cfg,
                    gpu_mode=mode,
                    sbatch_runner=fake_sbatch,
                    stream=io.StringIO(),
                )
                self.assertEqual(
                    rec["job_ids"],
                    {
                        "prep": "101",
                        "df": "102",
                        "geneclr": "103",
                        "dp": "104",
                        "prostt5": "105",
                        "integrate": "106",
                        "msa": "107",
                        "fold": "108",
                        "foldseek": "109",
                    },
                )
                self.assertEqual(len(calls), 9)

                by_stage = {Path(c[-1]).stem: c for c in calls}
                self.assertNotIn("--dependency=", " ".join(by_stage["prep"]))
                self.assertIn("--dependency=afterok:101", by_stage["df"])
                self.assertIn("--kill-on-invalid-dep=yes", by_stage["df"])
                self.assertIn("--dependency=afterok:101", by_stage["geneclr"])
                if mode == "parallel":
                    self.assertIn("--dependency=afterok:101", by_stage["dp"])
                    self.assertIn("--dependency=afterok:101", by_stage["prostt5"])
                else:
                    self.assertIn("--dependency=afterok:101:103", by_stage["dp"])
                    self.assertIn("--dependency=afterok:101:104", by_stage["prostt5"])
                self.assertIn("--kill-on-invalid-dep=yes", by_stage["dp"])
                self.assertIn("--dependency=afterok:102:103:104:105", by_stage["integrate"])
                self.assertIn("--kill-on-invalid-dep=yes", by_stage["integrate"])
                self.assertIn("--dependency=afterok:106", by_stage["msa"])
                self.assertIn("--dependency=afterok:107", by_stage["fold"])
                self.assertIn("--dependency=afterok:108", by_stage["foldseek"])

                # No singleton dependency anywhere
                for cmd in calls:
                    self.assertNotIn("singleton", " ".join(cmd))

    def test_resume_skip_and_force(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            genome = _touch(root / "sample1.fna")
            outdir = root / "out"
            workdir = outdir / "sample1"

            # Mark prep and df as already complete
            _touch(workdir / "prep" / "prep.done", "ok\n")
            _touch(workdir / "raw" / "defensefinder" / "df.done", "ok\n")

            calls: list[list[str]] = []
            seq = iter(["201", "202", "203", "204", "205", "206", "207"])

            def fake_sbatch(cmd: list[str]) -> str:
                calls.append(cmd)
                return next(seq)

            rec = submit_sample(
                "sample1",
                genome,
                outdir,
                cfg,
                gpu_mode="serial",
                sbatch_runner=fake_sbatch,
                stream=io.StringIO(),
            )
            self.assertEqual(
                rec["job_ids"],
                {
                    "prep": None,
                    "df": None,
                    "geneclr": "201",
                    "dp": "202",
                    "prostt5": "203",
                    "integrate": "204",
                    "msa": "205",
                    "fold": "206",
                    "foldseek": "207",
                },
            )
            by_stage = {Path(c[-1]).stem: c for c in calls}
            # geneclr has no upstream remaining -> no --dependency flag
            self.assertFalse(any(arg.startswith("--dependency=") for arg in by_stage["geneclr"]))
            # serial dp only depends on geneclr since prep was skipped
            self.assertIn("--dependency=afterok:201", by_stage["dp"])
            self.assertIn("--dependency=afterok:202", by_stage["prostt5"])
            # integrate depends on geneclr, dp, prostt5 since df was skipped
            self.assertIn("--dependency=afterok:201:202:203", by_stage["integrate"])
            self.assertIn("--dependency=afterok:204", by_stage["msa"])
            self.assertIn("--dependency=afterok:205", by_stage["fold"])
            self.assertIn("--dependency=afterok:206", by_stage["foldseek"])

            # Whole sample skip when terminal foldseek.done exists
            _touch(workdir / "structure" / "foldseek.done", "ok\n")
            prev_jobs_text = (workdir / "slurm" / "jobs.json").read_text()
            msg_buf = io.StringIO()
            calls2: list[list[str]] = []
            rec2 = submit_sample(
                "sample1",
                genome,
                outdir,
                cfg,
                sbatch_runner=lambda c: calls2.append(c) or "999",
                stream=msg_buf,
            )
            self.assertTrue(rec2["skipped"])
            self.assertEqual(calls2, [])
            self.assertIn("foldseek.done exists", msg_buf.getvalue())
            self.assertEqual((workdir / "slurm" / "jobs.json").read_text(), prev_jobs_text)

            # --force ignores all done markers and submits all 9 stages
            calls3: list[list[str]] = []
            seq3 = iter(["301", "302", "303", "304", "305", "306", "307", "308", "309"])
            rec3 = submit_sample(
                "sample1",
                genome,
                outdir,
                cfg,
                force=True,
                sbatch_runner=lambda c: calls3.append(c) or next(seq3),
                stream=io.StringIO(),
            )
            self.assertFalse(rec3["skipped"])
            self.assertEqual(len(calls3), 9)
            self.assertFalse((workdir / "structure" / "foldseek.done").exists())

            # --no-structure runs only the 6 core stages
            calls4: list[list[str]] = []
            seq4 = iter(["401", "402", "403", "404", "405", "406"])
            rec4 = submit_sample(
                "sample1",
                genome,
                outdir,
                cfg,
                include_structure=False,
                force=True,
                sbatch_runner=lambda c: calls4.append(c) or next(seq4),
                stream=io.StringIO(),
            )
            self.assertEqual(len(calls4), 6)
            self.assertEqual(list(rec4["job_ids"].keys()), ["prep", "df", "geneclr", "dp", "prostt5", "integrate"])

    def test_dry_run_outputs_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g1 = _touch(root / "inputs" / "alpha.fna")
            g2 = _touch(root / "inputs" / "beta.fa.gz")
            outdir = root / "out"

            # Ensure --dry-run succeeds even if sbatch is missing from PATH
            with patch("defensehub.cli.shutil.which", return_value=None):
                rc = cli_main(
                    [
                        "submit",
                        str(root / "inputs"),
                        "-o",
                        str(outdir),
                        "--dry-run",
                        "--gpu-mode",
                        "serial",
                        "--antidefense",
                        "--partition-cpu",
                        "cpu_fast",
                        "--partition-gpu",
                        "gpu_a100",
                    ]
                )
            self.assertEqual(rc, 0)

            for sample, expected_ids in (
                (
                    "alpha",
                    {
                        "prep": "DRY1", "df": "DRY2", "geneclr": "DRY3", "dp": "DRY4", "prostt5": "DRY5",
                        "integrate": "DRY6", "msa": "DRY7", "fold": "DRY8", "foldseek": "DRY9",
                    },
                ),
                (
                    "beta",
                    {
                        "prep": "DRY10", "df": "DRY11", "geneclr": "DRY12", "dp": "DRY13", "prostt5": "DRY14",
                        "integrate": "DRY15", "msa": "DRY16", "fold": "DRY17", "foldseek": "DRY18",
                    },
                ),
            ):
                wd = outdir / sample
                for sub in (
                    "prep",
                    "raw/defensefinder",
                    "raw/geneclr",
                    "raw/defensepredictor",
                    "integrated",
                    "logs",
                    "slurm",
                ):
                    self.assertTrue((wd / sub).is_dir())
                for stage in STAGES:
                    self.assertTrue((wd / "slurm" / f"{stage}.sbatch").is_file())
                jobs = json.loads((wd / "slurm" / "jobs.json").read_text())
                self.assertEqual(jobs["sample"], sample)
                self.assertEqual(jobs["gpu_mode"], "serial")
                self.assertEqual(jobs["job_ids"], expected_ids)
                self.assertTrue(jobs["dry_run"])

            self.assertIn("#SBATCH --partition=cpu_fast", (outdir / "alpha/slurm/prep.sbatch").read_text())
            self.assertIn("#SBATCH --partition=gpu_a100", (outdir / "alpha/slurm/dp.sbatch").read_text())
            self.assertIn("--antidefense", (outdir / "alpha/slurm/df.sbatch").read_text())

            tsv_lines = (outdir / "submitted_samples.tsv").read_text().strip().splitlines()
            self.assertEqual(len(tsv_lines), 3)
            self.assertEqual(tsv_lines[0], "sample\tgenome\tworkdir\tjob_ids")
            self.assertIn("prep=DRY1,df=DRY2,geneclr=DRY3,dp=DRY4,prostt5=DRY5,integrate=DRY6,msa=DRY7,fold=DRY8,foldseek=DRY9", tsv_lines[1])


class TestStatusWaitAndLocal(unittest.TestCase):
    def test_status_with_squeue_sacct_and_missing_sacct(self):
        with tempfile.TemporaryDirectory() as tmp:
            outdir = Path(tmp) / "out"
            wd = outdir / "g1"
            (wd / "slurm").mkdir(parents=True)
            (wd / "prep").mkdir(parents=True)
            (wd / "prep" / "prep.done").write_text("ok\n")
            (wd / "slurm" / "jobs.json").write_text(
                json.dumps(
                    {
                        "sample": "g1",
                        "genome": "/tmp/g1.fna",
                        "job_ids": {
                            "prep": None,
                            "df": "102",
                            "geneclr": "103",
                            "dp": "104",
                            "integrate": "105",
                        },
                    }
                )
            )

            def fake_squeue(cmd):
                return "104|RUNNING|None\n105|PENDING|Dependency\n"

            def fake_sacct(cmd):
                return (
                    "102|COMPLETED|0:0|00:01:20\n"
                    "102.batch|COMPLETED|0:0|00:01:20\n"
                    "103|FAILED|1:0|00:00:10\n"
                )

            rows = get_status_rows(outdir, squeue_runner=fake_squeue, sacct_runner=fake_sacct)
            by_stage = {r["stage"]: r for r in rows}
            self.assertEqual(by_stage["prep"]["state"], "SKIPPED")
            self.assertTrue(by_stage["prep"]["done"])
            self.assertEqual(by_stage["df"]["state"], "COMPLETED")
            self.assertEqual(by_stage["df"]["exit_code"], "0:0")
            self.assertEqual(by_stage["geneclr"]["state"], "FAILED")
            self.assertEqual(by_stage["dp"]["state"], "RUNNING")
            self.assertEqual(by_stage["dp"]["reason"], "-")
            self.assertEqual(by_stage["integrate"]["state"], "PENDING")
            self.assertEqual(by_stage["integrate"]["reason"], "Dependency")

            table = format_status_table(rows)
            self.assertIn("g1", table)
            self.assertIn("COMPLETED", table)
            self.assertIn("Dependency", table)
            self.assertIn("Samples complete: 0/1", table)

            # Missing sacct returns empty string without error
            rows_no_sacct = get_status_rows(outdir, squeue_runner=fake_squeue, sacct_runner=lambda _c: "")
            by_stage_no_sacct = {r["stage"]: r for r in rows_no_sacct}
            self.assertEqual(by_stage_no_sacct["df"]["state"], "UNKNOWN")
            self.assertEqual(by_stage_no_sacct["dp"]["state"], "RUNNING")

    def test_wait_for_jobs_success_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            wd = Path(tmp) / "s1"
            (wd / "integrated").mkdir(parents=True)
            rec = {
                "sample": "s1",
                "workdir": str(wd),
                "job_ids": {"prep": "1", "df": "2", "geneclr": "3", "dp": "4", "integrate": "5"},
                "skipped": False,
            }
            squeue_responses = iter(["5 PENDING\n", "5 RUNNING\n", ""])
            sleeps: list[float] = []

            def fake_sacct_ok(_cmd):
                return "\n".join(f"{i}|COMPLETED|0:0|00:00:05" for i in range(1, 6))

            (wd / "integrated" / "integrate.done").write_text("ok\n")
            ok, summaries = wait_for_jobs(
                [rec],
                poll_interval=30.0,
                squeue_runner=lambda _c: next(squeue_responses, ""),
                sacct_runner=fake_sacct_ok,
                sleep_fn=sleeps.append,
                stream=io.StringIO(),
            )
            self.assertTrue(ok)
            self.assertEqual(sleeps, [30.0, 30.0])
            self.assertFalse(summaries[0]["failed"])

            # Failure case: integrate.done missing and df failed
            (wd / "integrated" / "integrate.done").unlink()

            def fake_sacct_fail(_cmd):
                return "1|COMPLETED|0:0|00:00:02\n2|FAILED|1:0|00:00:03\n5|CANCELLED by 0|0:0|00:00:00\n"

            ok2, summaries2 = wait_for_jobs(
                [rec],
                squeue_runner=lambda _c: "",
                sacct_runner=fake_sacct_fail,
                sleep_fn=sleeps.append,
                stream=io.StringIO(),
            )
            self.assertFalse(ok2)
            self.assertTrue(summaries2[0]["failed"])

    def test_run_local_sequential_and_resume(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fasta = _touch(root / "ecoli.fna")
            outdir = root / "local_out"
            _touch(outdir / "ecoli" / "prep" / "prep.done", "ok\n")

            executed: list[tuple[list[str], dict]] = []

            def fake_run(cmd, cwd=None, env=None, check=True):
                executed.append((cmd, dict(env)))
                return subprocess.CompletedProcess(cmd, 0)

            run_local_sample(
                fasta,
                outdir,
                cfg,
                stages=("prep", "df", "dp", "integrate"),
                antidefense=True,
                cmd_runner=fake_run,
                stream=io.StringIO(),
            )
            # prep was skipped due to prep.done
            self.assertEqual([c[0][3] for c in executed], ["df", "dp", "integrate"])
            self.assertIn("--antidefense", executed[0][0])
            self.assertEqual(executed[1][0][0], cfg["python_dp"])
            self.assertEqual(executed[1][1]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(executed[0][1]["PYTHONPATH"], str(REPO_ROOT))

    def test_cli_errors_and_python_m_version(self):
        # Missing sbatch without --dry-run returns exit 1
        with tempfile.TemporaryDirectory() as tmp:
            fasta = _touch(Path(tmp) / "g.fna")
            with patch("defensehub.cli.shutil.which", return_value=None):
                rc = cli_main(["submit", str(fasta), "-o", str(Path(tmp) / "out")])
            self.assertEqual(rc, 1)

        self.assertEqual(parse_sbatch_job_id("12345;cluster\n"), "12345")

        res = subprocess.run(
            [sys.executable, "-m", "defensehub", "version"],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), f"defensehub {__version__}")

    def test_cli_list_config_status_and_wait_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fasta = _touch(root / "strain1.fna")
            cfg_file = root / "cfg.json"
            cfg_file.write_text(json.dumps({"partition_cpu": "cpu_test"}))
            list_file = root / "genomes.txt"
            list_file.write_text(f"{fasta}\tIHE_custom\n")
            outdir = root / "out"

            rc = cli_main(
                [
                    "submit",
                    "-o",
                    str(outdir),
                    "--list",
                    str(list_file),
                    "--config",
                    str(cfg_file),
                    "--dry-run",
                    "--wait",
                ]
            )
            self.assertEqual(rc, 0)
            prep_text = (outdir / "IHE_custom" / "slurm" / "prep.sbatch").read_text()
            self.assertIn("#SBATCH --partition=cpu_test", prep_text)
            self.assertIn(f"--config {cfg_file.resolve()}", prep_text)
            self.assertIn(f"--genome {fasta.resolve()}", prep_text)

            # `defensehub status` works cleanly on dry-run output
            with patch("defensehub.slurm._run_slurm_query", return_value=""):
                self.assertEqual(cli_main(["status", str(outdir)]), 0)
            # Invalid stage in run-local returns 1
            self.assertEqual(
                cli_main(["run-local", str(fasta), "-o", str(outdir), "--stages", "badstage"]),
                1,
            )


if __name__ == "__main__":
    unittest.main()
