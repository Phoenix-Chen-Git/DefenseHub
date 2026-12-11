"""Unit tests for Stage 4 structure/Foldseek classification and enrichment."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from defensehub.config import load_config
from defensehub.structure import (
    _classify_structure,
    _enrich_integrated_outputs,
    _parse_a3m_entries,
    _strip_insertions,
    run_foldseek,
)


def test_a3m_parsing_and_insertion_stripping():
    raw = "\x00>q1\nMKTAL\n>hit1\nMKabTAL\n\x00>hit2\nM-TAL\n"
    entries = _parse_a3m_entries(raw)
    assert len(entries) == 3
    assert _strip_insertions(entries[1][1]) == "MKTAL"
    assert _strip_insertions(entries[2][1]) == "M-TAL"


def test_structure_classification_thresholds():
    assert _classify_structure(88.0, 0.72, 1e-10, "ok") == "Known_Defense_Fold"
    assert _classify_structure(82.0, 0.44, 5e-2, "ok") == "Remote_Defense_Fold"
    assert _classify_structure(88.0, 0.72, 1e-10, "ok", target_activity="Antidefense") == "Known_Antidefense_Fold"
    assert _classify_structure(82.0, 0.44, 5e-2, "ok", target_activity="Antidefense") == "Remote_Antidefense_Fold"
    assert _classify_structure(78.0, None, None, "ok") == "Putative_Novel_Fold"
    assert _classify_structure(78.0, None, None, "ok", in_df_system=True) == "Known_NotInDB"
    assert _classify_structure(45.0, None, None, "ok") == "LowConf_Structure"
    assert _classify_structure(None, None, None, "skipped_gt_1500aa") == "Not_Folded"


def test_foldseek_enrichment_with_real_defense_db(tmp_path: Path):
    cfg = load_config()
    db_prefix = Path(cfg["defense_foldseek_db"])
    if not db_prefix.exists():
        return

    # Minimal integrated layout with 1 candidate; test _enrich_integrated_outputs and run_foldseek
    (tmp_path / "integrated").mkdir(parents=True)
    (tmp_path / "prep").mkdir(parents=True)
    (tmp_path / "structure" / "cifs").mkdir(parents=True)
    # Copy PDB as .cif-named file? No, run_foldseek globs *.cif; test _enrich_integrated_outputs directly
    # AND test run_foldseek on an empty cifs dir cleanly.
    all_df = pd.DataFrame([
        {
            "gene_id": "ctg_1", "contig": "ctg", "idx": 1, "start": 100, "end": 700, "strand": "+",
            "aa_len": 200, "partial": 0, "df_gene_name": "", "df_sys_ids": "", "df_types": "",
            "df_subtypes": "", "df_hmm_best_name": "", "df_hmm_best_score": None,
            "df_hmm_best_ieval": None, "df_hmm_n_hits": 0, "geneclr_logit": 9.5,
            "geneclr_above_F1": True, "geneclr_above_FDR1": True, "geneclr_above_FDR0.1": True,
            "dp_mean_log_odds": 6.2, "dp_sd": 0.2, "dp_min": 5.9, "dp_max": 6.5,
            "dp_strict": True, "dp_standard": True, "dp_sensitive": True, "in_df_system": False,
            "tools_supporting": "GeneCLR-DF;DefensePredictor", "n_tools_supporting": 2,
            "tier": "Tier2_HighConf_Novel", "locus_id": "NOVEL_ctg_1",
        }
    ])
    all_df.to_csv(tmp_path / "integrated" / "all_genes_integrated.tsv", sep="\t", index=False)
    cand_df = all_df.copy()
    cand_df["sequence"] = "M" * 200
    cand_df.to_csv(tmp_path / "integrated" / "defense_genes_all_candidates.tsv", sep="\t", index=False)
    sys_df = pd.DataFrame([
        {
            "system_id": "NOVEL_ctg_1", "source": "Integrated_Novel", "tier": "Tier2_HighConf_Novel",
            "type": "Unknown", "subtype": "Unknown", "activity": "Unknown", "contig": "ctg",
            "start": 100, "end": 700, "n_genes": 1, "gene_ids": "ctg_1", "gene_names": "",
            "supporting_tools": "GeneCLR-DF;DefensePredictor", "mean_geneclr_logit": 9.5,
            "max_geneclr_logit": 9.5, "mean_dp_log_odds": 6.2, "max_dp_log_odds": 6.2,
            "adjacent_novel_genes": "", "n_adjacent_novel": 0,
        }
    ])
    sys_df.to_csv(tmp_path / "integrated" / "defense_systems_integrated.tsv", sep="\t", index=False)
    (tmp_path / "integrated" / "summary.json").write_text(json.dumps({"sample": "demo", "total_orfs": 1, "tier_counts": {}}))
    (tmp_path / "integrated" / "report.md").write_text("# Demo Report\n")

    struct_df = pd.DataFrame([
        {
            "gene_id": "ctg_1", "msa_depth": 42, "fold_plddt": 89.4, "fold_ptm": 0.85,
            "fold_status": "ok", "fs_defense_system": "AbiE", "fs_defense_subsystem": "AbiE",
            "fs_defense_gene": "AbiE__AbiEii", "fs_tmscore": 0.78, "fs_evalue": 1e-12,
            "fs_fident": 0.24, "struct_class": "Known_Defense_Fold",
        }
    ])
    _enrich_integrated_outputs(tmp_path, struct_df, sample="demo")

    enriched_cand = pd.read_csv(tmp_path / "integrated" / "defense_genes_all_candidates.tsv", sep="\t")
    assert enriched_cand.loc[0, "fs_defense_system"] == "AbiE"
    assert enriched_cand.loc[0, "struct_class"] == "Known_Defense_Fold"
    enriched_sys = pd.read_csv(tmp_path / "integrated" / "defense_systems_integrated.tsv", sep="\t")
    assert enriched_sys.loc[0, "fs_top_defense_system"] == "AbiE"
    assert "AbiE" in (tmp_path / "integrated" / "report.md").read_text()
    assert "AbiE__AbiEii" in (tmp_path / "integrated" / "defense_browser.html").read_text()

    # Empty cifs dir run_foldseek completes cleanly
    pd.DataFrame([
        {"gene_id": "ctg_1", "aa_len": 200, "msa_depth": 1, "fold_plddt": None, "fold_ptm": None, "fold_sec": 0.0, "fold_status": "skipped_gt_1500aa", "cif_file": ""}
    ]).to_csv(tmp_path / "structure" / "fold_metrics.tsv", sep="\t", index=False)
    res = run_foldseek(tmp_path, cfg, sample="demo")
    assert res["counts"]["Not_Folded"] == 1
    assert (tmp_path / "structure" / "foldseek.done").is_file()


def test_prostt5_rescue_and_promiscuity_filter():
    from defensehub.integrate import _build_gene_table

    # 8 ORFs: 0-4 hit a promiscuous housekeeping target (>3 hits -> filtered out);
    # 5-6 are an adjacent genuine ProstT5 TA pair (Toxin + Antitoxin -> both rescued!);
    # 7 is a solo Antitoxin (no neighbor -> filtered out).
    orfs = pd.DataFrame([
        {"gene_id": f"c_{i}", "contig": "c", "idx": i, "start": i * 1000 + 1, "end": i * 1000 + 600,
         "strand": "+", "aa_len": 200, "partial": 0, "sequence": "M" * 200}
        for i in range(1, 9)
    ])
    empty_df_g = pd.DataFrame(columns=["replicon", "hit_id", "gene_name", "sys_id", "type", "subtype", "activity"])
    empty_df_s = pd.DataFrame(columns=["sys_id", "type", "subtype", "activity", "sys_beg", "sys_end", "protein_in_syst", "genes_count", "name_of_profiles_in_sys"])
    empty_df_h = pd.DataFrame(columns=["hit_id", "replicon", "hit_pos", "hit_sequence_length", "gene_name", "i_eval", "hit_score"])
    p5_df = pd.DataFrame([
        # 4 hits to same promiscuous target (>3 -> filtered)
        {"gene_id": "c_1", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "Ukko", "p5_defense_gene": "Ukko__UkkB1", "p5_fident": 0.2, "p5_evalue": 1e-25, "p5_bits": 900.0, "p5_qcov": 0.9, "p5_tcov": 0.9},
        {"gene_id": "c_2", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "Ukko", "p5_defense_gene": "Ukko__UkkB1", "p5_fident": 0.2, "p5_evalue": 1e-24, "p5_bits": 880.0, "p5_qcov": 0.9, "p5_tcov": 0.9},
        {"gene_id": "c_3", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "Ukko", "p5_defense_gene": "Ukko__UkkB1", "p5_fident": 0.2, "p5_evalue": 1e-23, "p5_bits": 860.0, "p5_qcov": 0.9, "p5_tcov": 0.9},
        {"gene_id": "c_4", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "Ukko", "p5_defense_gene": "Ukko__UkkB1", "p5_fident": 0.2, "p5_evalue": 1e-22, "p5_bits": 850.0, "p5_qcov": 0.9, "p5_tcov": 0.9},
        # Adjacent genuine TA pair (c_5 Toxin + c_6 Antitoxin)
        {"gene_id": "c_5", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "TADB3_TA", "p5_defense_gene": "TADB3_Type_II__Toxin_HipA", "p5_fident": 0.9, "p5_evalue": 1e-50, "p5_bits": 2000.0, "p5_qcov": 0.95, "p5_tcov": 0.95},
        {"gene_id": "c_6", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "TADB3_TA", "p5_defense_gene": "TADB3_Type_II__Antitoxin_HipB", "p5_fident": 0.9, "p5_evalue": 1e-20, "p5_bits": 500.0, "p5_qcov": 0.95, "p5_tcov": 0.95},
        # Solo Antitoxin far away (idx 8, gap > 2 from c_6? Wait: 8-6=2! Use idx 10? No, just c_8 has gap 2 -> actually check idx 8 vs 6 is gap 2, so make c_7 empty and check c_8? Wait: 8-6=2 IS neighbor! Make c_7 solo weak, test solo Antitoxin at idx 10!)
    ])
    # Add c_10 far away as solo Antitoxin
    orfs = pd.concat([orfs, pd.DataFrame([{"gene_id": "c_10", "contig": "c", "idx": 10, "start": 10001, "end": 10600, "strand": "+", "aa_len": 200, "partial": 0, "sequence": "M" * 200}])], ignore_index=True)
    p5_df = pd.concat([p5_df, pd.DataFrame([{"gene_id": "c_10", "prostt5_3di_conf": 0.9, "p5_activity": "Defense", "p5_defense_system": "TADB3_TA", "p5_defense_gene": "TADB3_Type_II__Antitoxin_Solo", "p5_fident": 0.3, "p5_evalue": 1e-20, "p5_bits": 500.0, "p5_qcov": 0.9, "p5_tcov": 0.9}])], ignore_index=True)

    genes = _build_gene_table(orfs, empty_df_g, empty_df_s, empty_df_h, None, None, load_config(), prostt5_df=p5_df)
    by_id = genes.set_index("gene_id")
    # Promiscuous Ukko__UkkB1 (4 hits) filtered out
    for i in range(1, 5):
        assert by_id.loc[f"c_{i}", "tier"] == "Not_Candidate"
        assert not bool(by_id.loc[f"c_{i}", "p5_rescue"])
    # Adjacent TA pair rescued
    assert by_id.loc["c_5", "tier"] == "Tier4_Sensitive_Candidate"
    assert bool(by_id.loc["c_5", "p5_rescue"])
    assert by_id.loc["c_5", "tools_supporting"] == "ProstT5-Foldseek"
    assert by_id.loc["c_6", "tier"] == "Tier4_Sensitive_Candidate"
    assert bool(by_id.loc["c_6", "p5_rescue"])
    # Solo Antitoxin far away filtered out
    assert by_id.loc["c_10", "tier"] == "Not_Candidate"


def test_smart_fold_selection_and_prostt5_3di_class(tmp_path: Path):
    from defensehub.structure import _select_fold_targets

    cfg = load_config()
    # Verify ESMFold2 quality is NEVER compromised in default smart mode
    assert cfg["fold_mode"] == "smart"
    assert cfg["fold_num_loops"] == 3
    assert cfg["fold_num_sampling_steps"] == 50
    assert len(cfg["msa_dbs"]) == 4

    (tmp_path / "integrated").mkdir(parents=True)
    cand_df = pd.DataFrame([
        # g1: DF/ML candidate MISSED by ProstT5 -> MUST fold with full ESMFold2!
        {"gene_id": "g1", "p5_evalue": None, "p5_qcov": None, "p5_tcov": None, "p5_rescue": False},
        # g2: DF/ML candidate with weak/partial ProstT5 hit -> MUST fold with full ESMFold2!
        {"gene_id": "g2", "p5_evalue": 1e-4, "p5_qcov": 0.40, "p5_tcov": 0.40, "p5_rescue": False},
        # g3: DF/ML candidate cleanly matched by ProstT5 -> SKIP ESMFold2 (use ProstT5 3Di)
        {"gene_id": "g3", "p5_evalue": 1e-20, "p5_qcov": 0.85, "p5_tcov": 0.85, "p5_rescue": False},
        # g4: ProstT5-only rescue -> SKIP ESMFold2 (already found by ProstT5)
        {"gene_id": "g4", "p5_evalue": 1e-30, "p5_qcov": 0.90, "p5_tcov": 0.90, "p5_rescue": True},
    ])
    cand_df.to_csv(tmp_path / "integrated" / "defense_genes_all_candidates.tsv", sep="\t", index=False)
    recs = [(f"g{i}", "M" * 200) for i in range(1, 5)]

    to_fold, handled = _select_fold_targets(tmp_path, cfg, recs)
    assert [g for g, _ in to_fold] == ["g1", "g2"]
    assert handled == {"g3", "g4"}

    # Full mode folds all 4 candidates
    full_cfg = dict(cfg, fold_mode="full")
    to_fold_all, handled_all = _select_fold_targets(tmp_path, full_cfg, recs)
    assert len(to_fold_all) == 4
    assert handled_all == set()

    # Verify prostt5_3di classification
    assert _classify_structure(None, None, 1e-20, "prostt5_3di") == "ProstT5_Defense_Fold"
    assert _classify_structure(None, None, 1e-20, "prostt5_3di", target_activity="Antidefense") == "ProstT5_Antidefense_Fold"
