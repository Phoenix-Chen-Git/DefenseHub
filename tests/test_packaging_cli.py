"""Comprehensive tests for DefenseHub v0.2 packaging, layered config, CLI, DB bundle, matrix, and IDM."""
from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from defensehub import __version__
from defensehub.batch_local import write_cohort_portal
from defensehub.browser import _build_payload, _render_html_str
from defensehub.cli import main as cli_main
from defensehub.config import load_config
from defensehub.integrate import _annotate_island_dark_matter
from defensehub.matrix import generate_antiplasmid_matrix
from defensehub.setup_tools import build_manifest_from_dir, install_db_bundle, run_doctor, sha256_file


def test_version_and_cli_help(capsys):
    assert __version__ == "0.2.0"
    rc = cli_main(["version"])
    assert rc == 0
    assert "0.2.0" in capsys.readouterr().out


def test_layered_config_env_and_file_override(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DEFENSEHUB_IGNORE_USER_CONFIG", "1")
    fake_db = tmp_path / "custom_db"
    monkeypatch.setenv("DEFENSEHUB_DB_DIR", str(fake_db))
    monkeypatch.setenv("DEFENSEHUB_FOLD_MODE", "full")

    cfg_file = tmp_path / "override.json"
    cfg_file.write_text(json.dumps({"dp_strict": 5.5, "cluster_gap": 4}), encoding="utf-8")

    cfg = load_config(cfg_file)
    assert cfg["dp_strict"] == 5.5
    assert cfg["cluster_gap"] == 4
    assert cfg["fold_mode"] == "full"
    assert cfg["defense_foldseek_db"] == str(fake_db.resolve() / "defense_foldseek_db" / "defense_db")
    assert cfg["prostt5_cnn_ckpt"] == str(fake_db.resolve() / "prostt5_cnn" / "model.pt")


def test_init_config_cli(tmp_path: Path, capsys):
    out_cfg = tmp_path / "my_config.json"
    rc = cli_main(["init-config", "-o", str(out_cfg)])
    assert rc == 0
    assert out_cfg.is_file()
    loaded = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert "defense_foldseek_db" in loaded
    assert "fold_mode" in loaded
    # Second call without --force should fail cleanly
    with pytest.raises(FileExistsError):
        cli_main(["init-config", "-o", str(out_cfg)])
    assert cli_main(["init-config", "-o", str(out_cfg), "--force"]) == 0


def test_doctor_healthy_and_missing(tmp_path: Path, monkeypatch, capsys):
    # On this server, default config should be healthy
    rc = cli_main(["doctor", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["healthy_core"] is True
    assert out["n_missing_required"] == 0

    # When pointed to an empty DB dir, doctor should cleanly report missing required DB
    monkeypatch.setenv("DEFENSEHUB_IGNORE_USER_CONFIG", "1")
    monkeypatch.setenv("DEFENSEHUB_DB_DIR", str(tmp_path / "nonexistent_db"))
    rc2 = cli_main(["doctor", "--json"])
    out2 = json.loads(capsys.readouterr().out)
    assert rc2 == 1
    assert out2["healthy_core"] is False
    assert out2["n_missing_required"] >= 2


def test_download_db_offline_unpack_and_sha_check(tmp_path: Path, capsys):
    bundle = Path("/home/shuaiyuchen/DefenseHub/dist/defensehub-db-v3.tar.gz")
    if not bundle.is_file():
        pytest.skip("Release tarball not built yet")

    good_sha = sha256_file(bundle)
    dest = tmp_path / "unpacked_db"

    # Bad SHA-256 must fail
    rc_bad = cli_main(["download-db", "--from-file", str(bundle), "--dest", str(dest), "--sha256", "0" * 64])
    assert rc_bad == 1

    # Valid SHA-256 must unpack cleanly with all expected runtime files
    rc_ok = cli_main(["download-db", "--from-file", str(bundle), "--dest", str(dest), "--sha256", good_sha])
    assert rc_ok == 0
    res = json.loads(capsys.readouterr().out)
    assert res["n_structures"] == 4331
    assert (dest / "defense_foldseek_db" / "defense_db").is_file()
    assert (dest / "defense_foldseek_db" / "metadata.tsv").is_file()
    assert (dest / "prostt5_cnn" / "model.pt").is_file()

    # Path traversal protection test
    evil_tar = tmp_path / "evil.tar.gz"
    dummy = tmp_path / "x.txt"
    dummy.write_text("hi")
    with tarfile.open(evil_tar, "w:gz") as tf:
        tf.add(dummy, arcname="../escaped.txt")
    with pytest.raises(ValueError, match="Unsafe path"):
        install_db_bundle(tmp_path / "evil_dest", from_file=evil_tar)


def test_matrix_cli_synthetic_and_portal_portability(tmp_path: Path, capsys):
    cohort = tmp_path / "demo_cohort"
    cohort.mkdir()

    mat_df = pd.DataFrame([
        {"sample_id": "S_clean", "plate": "P1", "well": "A01", "species": "Bacteroides theta", "genus": "Bacteroides",
         "RM_Type_I": 0, "RM_Type_II": 0, "pAgo": 0, "McrBC": 0, "Cas": 1},
        {"sample_id": "S_single", "plate": "P1", "well": "A02", "species": "Bacteroides fragilis", "genus": "Bacteroides",
         "RM_Type_I": 0, "RM_Type_II": 0, "pAgo": 1, "McrBC": 0, "Cas": 0},
        {"sample_id": "S_high", "plate": "P1", "well": "A03", "species": "Phocaeicola dorei", "genus": "Phocaeicola",
         "RM_Type_I": 2, "RM_Type_II": 2, "pAgo": 1, "McrBC": 1, "Cas": 1},
    ])
    mat_df.to_csv(cohort / "demo_system_matrix.tsv", sep="\t", index=False)

    summ_df = pd.DataFrame([
        {"sample_id": "S_clean", "plate": "P1", "well": "A01", "species": "Bacteroides theta", "genus": "Bacteroides",
         "total_orfs": 4000, "total_candidates": 200, "df_systems": 1, "tier2_novel_loci": 5, "prostt5_only_genes": 10, "df_system_types": "Cas"},
        {"sample_id": "S_single", "plate": "P1", "well": "A02", "species": "Bacteroides fragilis", "genus": "Bacteroides",
         "total_orfs": 4200, "total_candidates": 210, "df_systems": 1, "tier2_novel_loci": 6, "prostt5_only_genes": 12, "df_system_types": "pAgo"},
        {"sample_id": "S_high", "plate": "P1", "well": "A03", "species": "Phocaeicola dorei", "genus": "Phocaeicola",
         "total_orfs": 4500, "total_candidates": 250, "df_systems": 7, "tier2_novel_loci": 8, "prostt5_only_genes": 15, "df_system_types": "RM_Type_I;RM_Type_II;pAgo;McrBC;Cas"},
    ])
    summ_df.to_csv(cohort / "demo_strain_summary.tsv", sep="\t", index=False)

    # Test portal view.sh portability (must NOT hardcode /home/shuaiyuchen)
    view_sh = write_cohort_portal(cohort, summ_df, ["RM_Type_I", "RM_Type_II", "pAgo", "McrBC", "Cas"], prefix="demo")
    assert view_sh.is_file()
    assert (cohort / "index.html").is_file()
    assert "DEFENSEHUB_PYTHON" in view_sh.read_text(encoding="utf-8")

    # Test matrix CLI (auto-detects prefix 'demo')
    capsys.readouterr()
    rc = cli_main(["matrix", str(cohort), "--no-static"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["n_strains"] == 3
    csv_df = pd.read_csv(res["csv"])
    assert list(csv_df["sample_id"]) == ["S_clean", "S_single", "S_high"]
    assert list(csv_df["barrier_tier"]) == ["0_Red_Clean", "1_Red_SingleBarrier", "4plus_Red_High"]
    assert Path(res["html"]).is_file()


def test_build_manifest_from_dir(tmp_path: Path):
    gdir = tmp_path / "genomes"
    gdir.mkdir()
    (gdir / "strainA.fna").write_text(">c1\nATGAAATTTCCCGGG\n")
    (gdir / "strainB.fasta").write_text(">c1\nATGCCCGGGTTTAAA\n")
    out_tsv = build_manifest_from_dir(gdir, tmp_path / "manifest.tsv")
    mdf = pd.read_csv(out_tsv, sep="\t")
    assert len(mdf) == 2
    assert set(mdf["sample_id"]) == {"strainA", "strainB"}


def test_island_dark_matter_and_browser_deeplink():
    # 7 genes on contig 1:
    # idx 1: Tier4 candidate; idx 2-4: 3 Not_Candidate ORFs (idx 2 has weak ProstT5); idx 5: Tier1 AbiE; idx 6-7: background far away
    df = pd.DataFrame([
        {"gene_id": "c_1", "contig": "c", "idx": 1, "start": 100, "end": 500, "strand": "+", "aa_len": 130,
         "tier": "Tier4_Sensitive_Candidate", "df_types": "", "df_gene_name": "", "df_hmm_best_name": "",
         "tools_supporting": "GeneCLR-DF", "locus_id": "L1", "geneclr_logit": -2.0, "dp_mean_log_odds": -1.0,
         "p5_defense_system": "", "p5_defense_gene": "", "p5_activity": "", "p5_evalue": float("nan"), "p5_qcov": float("nan"), "p5_tcov": float("nan")},
        {"gene_id": "c_2", "contig": "c", "idx": 2, "start": 600, "end": 950, "strand": "+", "aa_len": 115,
         "tier": "Not_Candidate", "df_types": "", "df_gene_name": "", "df_hmm_best_name": "",
         "tools_supporting": "", "locus_id": "", "geneclr_logit": -8.0, "dp_mean_log_odds": -9.0,
         "p5_defense_system": "NetFlax_TA", "p5_defense_gene": "M213", "p5_activity": "Defense", "p5_evalue": 4e-4, "p5_qcov": 0.78, "p5_tcov": 0.95},
        {"gene_id": "c_3", "contig": "c", "idx": 3, "start": 960, "end": 1300, "strand": "+", "aa_len": 110,
         "tier": "Not_Candidate", "df_types": "", "df_gene_name": "", "df_hmm_best_name": "",
         "tools_supporting": "", "locus_id": "", "geneclr_logit": -7.0, "dp_mean_log_odds": -7.0,
         "p5_defense_system": "", "p5_defense_gene": "", "p5_activity": "", "p5_evalue": float("nan"), "p5_qcov": float("nan"), "p5_tcov": float("nan")},
        {"gene_id": "c_4", "contig": "c", "idx": 4, "start": 1310, "end": 1800, "strand": "+", "aa_len": 160,
         "tier": "Not_Candidate", "df_types": "", "df_gene_name": "", "df_hmm_best_name": "",
         "tools_supporting": "", "locus_id": "", "geneclr_logit": -6.0, "dp_mean_log_odds": -5.0,
         "p5_defense_system": "", "p5_defense_gene": "", "p5_activity": "", "p5_evalue": float("nan"), "p5_qcov": float("nan"), "p5_tcov": float("nan")},
        {"gene_id": "c_5", "contig": "c", "idx": 5, "start": 1900, "end": 2800, "strand": "+", "aa_len": 300,
         "tier": "Tier1_Known_System", "df_types": "AbiE", "df_gene_name": "AbiEii", "df_hmm_best_name": "AbiEii",
         "tools_supporting": "DefenseFinder", "locus_id": "SYS1", "geneclr_logit": 5.0, "dp_mean_log_odds": 5.0,
         "p5_defense_system": "AbiE", "p5_defense_gene": "AbiEii", "p5_activity": "Defense", "p5_evalue": 1e-25, "p5_qcov": 0.9, "p5_tcov": 0.9},
        {"gene_id": "c_6", "contig": "c", "idx": 6, "start": 9000, "end": 9500, "strand": "-", "aa_len": 160,
         "tier": "Not_Candidate", "df_types": "", "df_gene_name": "", "df_hmm_best_name": "",
         "tools_supporting": "", "locus_id": "", "geneclr_logit": -9.0, "dp_mean_log_odds": -9.0,
         "p5_defense_system": "", "p5_defense_gene": "", "p5_activity": "", "p5_evalue": float("nan"), "p5_qcov": float("nan"), "p5_tcov": float("nan")},
    ])
    ann = _annotate_island_dark_matter(df)
    flagged = set(ann.loc[ann["island_dark_matter"], "gene_id"])
    assert flagged == {"c_2", "c_3", "c_4"}
    assert "AbiE" in ann.loc[ann["gene_id"] == "c_2", "island_context"].iloc[0]
    assert "WeakP5(NetFlax_TA)" in ann.loc[ann["gene_id"] == "c_2", "island_context"].iloc[0]

    # Browser payload + HTML includes IDM_c_2-4 locus and URL deep-link support
    sys_df = pd.DataFrame([
        {"system_id": "SYS1", "source": "DefenseFinder", "tier": "Tier1_Known_System", "type": "AbiE",
         "subtype": "AbiE", "contig": "c", "start": 1900, "end": 2800, "n_genes": 1, "gene_ids": "c_5",
         "gene_names": "AbiEii", "supporting_tools": "DefenseFinder", "max_geneclr_logit": 5.0,
         "max_dp_log_odds": 5.0, "n_adjacent_novel": 0, "adjacent_novel_genes": ""}
    ])
    payload = _build_payload(ann, sys_df, {"sample": "demo", "total_orfs": 6, "tier_counts": {}, "thresholds": {}}, {"c": 10000})
    idm_loci = [s for s in payload["systems"] if s["source"] == "Island_DarkMatter"]
    assert len(idm_loci) == 1
    assert idm_loci[0]["id"] == "IDM_c_2-4"
    html = _render_html_str(payload)
    assert "URLSearchParams" in html
    assert "IDM_c_2-4" in html
