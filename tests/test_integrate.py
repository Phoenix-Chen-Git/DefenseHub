"""Tests for defensehub.integrate."""
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from defensehub.config import DEFAULTS
from defensehub.integrate import (
    GENE_TABLE_COLUMNS,
    SYSTEM_TABLE_COLUMNS,
    run_integrate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_IHE_DIR = REPO_ROOT / "test_runs" / "IHE3034"


def _write_orfs(workdir: Path, rows: list[dict], with_gff_fasta: dict[str, str] | None = None) -> None:
    prep = workdir / "prep"
    prep.mkdir(parents=True, exist_ok=True)
    cols = ["gene_id", "contig", "idx", "start", "end", "strand", "aa_len", "partial", "sequence"]
    pd.DataFrame(rows, columns=cols).to_csv(prep / "orfs.tsv", sep="\t", index=False)

    if with_gff_fasta is not None:
        lines = ["##gff-version 3"]
        for contig, seq in with_gff_fasta.items():
            lines.append(f"##sequence-region {contig} 1 {len(seq)}")
        for r in rows:
            lines.append(
                f"{r['contig']}\tPyrodigal\tCDS\t{r['start']}\t{r['end']}\t.\t{r['strand']}\t0\tID={r['gene_id']};locus_tag={r['gene_id']}"
            )
        lines.append("##FASTA")
        for contig, seq in with_gff_fasta.items():
            lines.append(f">{contig}")
            lines.append(seq)
        (prep / "genome.gff").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_df(
    workdir: Path,
    genes_rows: list[dict] | None = None,
    systems_rows: list[dict] | None = None,
    hmmer_rows: list[dict] | None = None,
) -> None:
    df_dir = workdir / "raw" / "defensefinder"
    df_dir.mkdir(parents=True, exist_ok=True)

    genes_cols = [
        "replicon", "hit_id", "gene_name", "hit_pos", "model_fqn", "sys_id",
        "sys_wholeness", "sys_score", "hit_status", "hit_i_eval", "hit_score",
        "type", "subtype", "activity",
    ]
    systems_cols = [
        "sys_id", "type", "subtype", "activity", "sys_beg", "sys_end",
        "protein_in_syst", "genes_count", "name_of_profiles_in_sys",
    ]
    hmmer_cols = [
        "hit_id", "replicon", "hit_pos", "hit_sequence_length", "gene_name",
        "i_eval", "hit_score", "hit_profile_cov", "hit_seq_cov",
    ]
    pd.DataFrame(genes_rows or [], columns=genes_cols).to_csv(df_dir / "df_genes.tsv", sep="\t", index=False)
    pd.DataFrame(systems_rows or [], columns=systems_cols).to_csv(df_dir / "df_systems.tsv", sep="\t", index=False)
    pd.DataFrame(hmmer_rows or [], columns=hmmer_cols).to_csv(df_dir / "df_hmmer.tsv", sep="\t", index=False)


def _write_geneclr(workdir: Path, rows: list[dict]) -> None:
    out = workdir / "raw" / "geneclr"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["hit_id", "logit_Def", "above_F1_thresh", "above_FDR_1p_thresh", "above_FDR_0.1p_thresh"]
    pd.DataFrame(rows, columns=cols).to_csv(out / "geneclr.tsv", sep="\t", index=False)


def _write_dp(workdir: Path, rows: list[dict]) -> None:
    out = workdir / "raw" / "defensepredictor"
    out.mkdir(parents=True, exist_ok=True)
    cols = [
        "protein_context_id", "mean_log_odds", "sd_log_odds",
        "min_log_odds", "max_log_odds", "extra_feature_0",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(out / "defense_predictor.csv", index=False)


def _make_orf_rows(contig: str, count: int, step: int = 100) -> list[dict]:
    rows = []
    for idx in range(1, count + 1):
        start = (idx - 1) * step + 1
        end = start + 60
        rows.append({
            "gene_id": f"{contig}_{idx}",
            "contig": contig,
            "idx": idx,
            "start": start,
            "end": end,
            "strand": "+" if idx % 2 else "-",
            "aa_len": 20,
            "partial": 0,
            "sequence": "M" + "A" * 19,
        })
    return rows


def test_tier_logic_and_tool_aggregation(tmp_path: Path) -> None:
    """Verify exact tier priority, tool counts, DF multi-row aggregation, and HMM best-hit picking."""
    orfs = _make_orf_rows("ctg_1", 12)
    _write_orfs(tmp_path, orfs, with_gff_fasta={"ctg_1": "ACGT" * 400})

    # Gene 1 in DF system (despite terrible ML scores -> Tier1) AND duplicated in df_genes for 2 systems?
    # Keep 2 DF systems cleanly separated on genes 1 and 2, plus test df_genes multi-row on gene 1.
    _write_df(
        tmp_path,
        genes_rows=[
            {
                "replicon": "ctg_1", "hit_id": "ctg_1_1", "gene_name": "SysA__A1", "hit_pos": 1,
                "model_fqn": "mA", "sys_id": "sys_A", "sys_wholeness": 1.0, "sys_score": 1.0,
                "hit_status": "mandatory", "hit_i_eval": 1e-20, "hit_score": 100.0,
                "type": "TypeA", "subtype": "SubA", "activity": "Defense",
            },
            {
                "replicon": "ctg_1", "hit_id": "ctg_1_1", "gene_name": "SysB__B1", "hit_pos": 1,
                "model_fqn": "mB", "sys_id": "sys_B", "sys_wholeness": 1.0, "sys_score": 1.0,
                "hit_status": "accessory", "hit_i_eval": 1e-10, "hit_score": 50.0,
                "type": "TypeB", "subtype": "SubB", "activity": "Defense",
            },
        ],
        systems_rows=[
            {
                "sys_id": "sys_A", "type": "TypeA", "subtype": "SubA", "activity": "Defense",
                "sys_beg": "ctg_1_1", "sys_end": "ctg_1_1", "protein_in_syst": "ctg_1_1",
                "genes_count": 1, "name_of_profiles_in_sys": "SysA__A1",
            },
            {
                "sys_id": "sys_B", "type": "TypeB", "subtype": "SubB", "activity": "Defense",
                "sys_beg": "ctg_1_1", "sys_end": "ctg_1_1", "protein_in_syst": "ctg_1_1",
                "genes_count": 1, "name_of_profiles_in_sys": "SysB__B1",
            },
        ],
        hmmer_rows=[
            # Gene 1 (system member)
            {"hit_id": "ctg_1_1", "replicon": "ctg_1", "hit_pos": 1, "hit_sequence_length": 20, "gene_name": "SysA__A1", "i_eval": 1e-20, "hit_score": 100.0, "hit_profile_cov": 0.9, "hit_seq_cov": 0.9},
            # Gene 5 (solo HMM with 2 hits -> pick highest score 88.5)
            {"hit_id": "ctg_1_5", "replicon": "ctg_1", "hit_pos": 5, "hit_sequence_length": 20, "gene_name": "Weak__Hit", "i_eval": 1e-5, "hit_score": 30.0, "hit_profile_cov": 0.5, "hit_seq_cov": 0.5},
            {"hit_id": "ctg_1_5", "replicon": "ctg_1", "hit_pos": 5, "hit_sequence_length": 20, "gene_name": "Best__Hit", "i_eval": 1e-15, "hit_score": 88.5, "hit_profile_cov": 0.9, "hit_seq_cov": 0.9},
            # Gene 7 (solo HMM -> 1 std tool alone -> Tier3)
            {"hit_id": "ctg_1_7", "replicon": "ctg_1", "hit_pos": 7, "hit_sequence_length": 20, "gene_name": "Solo__HMM", "i_eval": 1e-8, "hit_score": 45.0, "hit_profile_cov": 0.8, "hit_seq_cov": 0.8},
        ],
    )

    # Edge cases across genes 1..12:
    # 1: Tier1 (in DF system, low ML scores)
    # 2: Tier2 via GeneCLR FDR0.1% alone
    # 3: Tier2 via DP strict (>= 4.0) alone
    # 4: Tier2 via 2 standard tools (GeneCLR FDR1 + DP standard 2.1)
    # 5: Tier2 via 2 standard tools (DF solo HMM + DP standard 2.0)
    # 6: Tier3 via 1 standard tool (GeneCLR FDR1) + 1 sensitive tool (DP 0.5) -> tools_supporting has BOTH, tier is Tier3!
    # 7: Tier3 via DF solo HMM alone
    # 8: Tier4 via GeneCLR F1 only
    # 9: Tier4 via DP sensitive (0.0) only
    # 10: Tier4 via both GeneCLR F1 and DP sensitive (0.5) (0 standard tools -> still Tier4!)
    # 11: Not_Candidate (below all thresholds)
    # 12: Not_Candidate (missing from DP, below GeneCLR F1)
    gclr_rows = [
        {"hit_id": "ctg_1_1", "logit_Def": -10.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_2", "logit_Def": 9.0, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": True},
        {"hit_id": "ctg_1_3", "logit_Def": -8.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_4", "logit_Def": 0.5, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_5", "logit_Def": -6.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_6", "logit_Def": 0.1, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_7", "logit_Def": -7.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_8", "logit_Def": -3.0, "above_F1_thresh": True, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_9", "logit_Def": -8.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_10", "logit_Def": -2.5, "above_F1_thresh": True, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_11", "logit_Def": -9.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
        {"hit_id": "ctg_1_12", "logit_Def": -9.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False},
    ]
    _write_geneclr(tmp_path, gclr_rows)

    dp_scores = {
        "ctg_1_1": -5.0,
        "ctg_1_2": -2.0,
        "ctg_1_3": 4.0,   # exact strict boundary
        "ctg_1_4": 2.1,
        "ctg_1_5": 2.0,   # exact standard boundary
        "ctg_1_6": 0.5,   # sensitive only
        "ctg_1_7": -1.0,
        "ctg_1_8": -1.5,
        "ctg_1_9": 0.0,   # exact sensitive boundary
        "ctg_1_10": 0.5,
        "ctg_1_11": -0.01,
        # ctg_1_12 intentionally omitted from DP -> LEFT JOIN NaN
    }
    dp_rows = [
        {
            "protein_context_id": f"{gid}|ctg_1|{orfs[i]['start']}|{orfs[i]['strand']}",
            "mean_log_odds": score,
            "sd_log_odds": 0.1,
            "min_log_odds": score - 0.2,
            "max_log_odds": score + 0.2,
            "extra_feature_0": 999.0,
        }
        for i, (gid, score) in enumerate(dp_scores.items())
    ]
    _write_dp(tmp_path, dp_rows)

    summary = run_integrate(tmp_path, dict(DEFAULTS), sample="edge_test")
    assert summary["sample"] == "edge_test"
    assert summary["total_orfs"] == 12

    genes_df = pd.read_csv(
        tmp_path / "integrated" / "all_genes_integrated.tsv",
        sep="\t",
        keep_default_na=False,
    )
    assert list(genes_df.columns) == GENE_TABLE_COLUMNS
    assert "sequence" not in genes_df.columns
    assert len(genes_df) == 12

    by_id = genes_df.set_index("gene_id")
    assert by_id.loc["ctg_1_1", "df_sys_ids"] == "sys_A;sys_B"
    assert by_id.loc["ctg_1_1", "df_gene_name"] == "SysA__A1;SysB__B1"
    assert by_id.loc["ctg_1_1", "df_types"] == "TypeA;TypeB"
    assert by_id.loc["ctg_1_1", "df_subtypes"] == "SubA;SubB"
    assert by_id.loc["ctg_1_5", "df_hmm_best_name"] == "Best__Hit"
    assert float(by_id.loc["ctg_1_5", "df_hmm_best_score"]) == pytest.approx(88.5)
    assert int(by_id.loc["ctg_1_5", "df_hmm_n_hits"]) == 2

    expected_tiers = {
        "ctg_1_1": "Tier1_Known_System",
        "ctg_1_2": "Tier2_HighConf_Novel",
        "ctg_1_3": "Tier2_HighConf_Novel",
        "ctg_1_4": "Tier2_HighConf_Novel",
        "ctg_1_5": "Tier2_HighConf_Novel",
        "ctg_1_6": "Tier3_MediumConf_Novel",
        "ctg_1_7": "Tier3_MediumConf_Novel",
        "ctg_1_8": "Tier4_Sensitive_Candidate",
        "ctg_1_9": "Tier4_Sensitive_Candidate",
        "ctg_1_10": "Tier4_Sensitive_Candidate",
        "ctg_1_11": "Not_Candidate",
        "ctg_1_12": "Not_Candidate",
    }
    for gid, exp_tier in expected_tiers.items():
        assert by_id.loc[gid, "tier"] == exp_tier

    # Gene 6 has GeneCLR standard + DP sensitive -> 2 tools supporting, yet Tier3!
    assert by_id.loc["ctg_1_6", "tools_supporting"] == "GeneCLR-DF;DefensePredictor"
    assert int(by_id.loc["ctg_1_6", "n_tools_supporting"]) == 2
    assert by_id.loc["ctg_1_12", "dp_mean_log_odds"] == ""
    assert not bool(by_id.loc["ctg_1_12", "dp_sensitive"])
    assert by_id.loc["ctg_1_11", "locus_id"] == ""
    assert (tmp_path / "integrated" / "integrate.done").exists()


def test_clustering_gaps_tier4_isolation_and_adjacent_annotation(tmp_path: Path) -> None:
    """Verify cluster_gap, Tier4 gap==0 isolation, contig separation, and adjacent_gap."""
    # Contig A: 30 ORFs; Contig B: 5 ORFs
    orfs = _make_orf_rows("ctgA", 30) + _make_orf_rows("ctgB", 5)
    _write_orfs(tmp_path, orfs)

    # DF system on ctgA: idx 10, 11, 13 (idx 12 is an internal gap!)
    _write_df(
        tmp_path,
        genes_rows=[
            {"replicon": "ctgA", "hit_id": "ctgA_10", "gene_name": "G10", "hit_pos": 10, "model_fqn": "m", "sys_id": "DF_1", "sys_wholeness": 1.0, "sys_score": 3.0, "hit_status": "mandatory", "hit_i_eval": 1e-20, "hit_score": 100.0, "type": "Cas", "subtype": "Cas1", "activity": "Defense"},
            {"replicon": "ctgA", "hit_id": "ctgA_11", "gene_name": "G11", "hit_pos": 11, "model_fqn": "m", "sys_id": "DF_1", "sys_wholeness": 1.0, "sys_score": 3.0, "hit_status": "mandatory", "hit_i_eval": 1e-20, "hit_score": 100.0, "type": "Cas", "subtype": "Cas2", "activity": "Defense"},
            {"replicon": "ctgA", "hit_id": "ctgA_13", "gene_name": "G13", "hit_pos": 13, "model_fqn": "m", "sys_id": "DF_1", "sys_wholeness": 1.0, "hit_score": 100.0, "hit_i_eval": 1e-20, "type": "Cas", "subtype": "Cas3", "activity": "Defense"},
        ],
        systems_rows=[
            {
                "sys_id": "DF_1", "type": "Cas", "subtype": "CasI", "activity": "Defense",
                "sys_beg": "ctgA_10", "sys_end": "ctgA_13",
                "protein_in_syst": "ctgA_13,ctgA_10,ctgA_11",  # deliberately unsorted input order
                "genes_count": 3, "name_of_profiles_in_sys": "G10,G11,G13",
            }
        ],
        hmmer_rows=[],
    )

    # Novel candidates on ctgA:
    # - idx 1 (Tier2) and idx 5 (Tier3): intervening ORFs = 5 - 1 - 1 = 3 == cluster_gap -> MERGE (NOVEL_ctgA_1, Tier2)
    # - idx 7 (Tier3) relative to idx 10 (DF_1 start): intervening = 10 - 7 - 1 = 2 == adjacent_gap -> ADJACENT
    # - idx 6 (Tier3) relative to idx 10 (DF_1 start): intervening = 10 - 6 - 1 = 3 > adjacent_gap -> NOT ADJACENT
    #   Wait: idx 5..7 gap = 1 <= 3 so 1,5,6,7 would merge! Let's place cluster 1 cleanly away from DF_1:
    #   Cluster 1: idx 1 (Tier2), idx 5 (Tier3) -> gap=3 <= 3 (merged!)
    #   Singleton: idx 17 (Tier3) -> gap from 16 (adjacent to DF_1):
    #   Wait let's test adjacency cleanly:
    #   - idx 7 (Tier3): intervening to DF_1(10) = 2 <= 2 -> adjacent
    #   - idx 12 (Tier2): inside DF_1(10..13) -> gap = 0 <= 2 -> adjacent
    #   - idx 16 (Tier4): intervening to DF_1(13) = 2 <= 2 -> adjacent!
    #   - idx 17 (Tier4): intervening to DF_1(13) = 3 > 2 -> NOT adjacent!
    #     AND idx 16 & 17 are strictly adjacent Tier4 (gap=0) -> merge into one Tier4 locus!
    #   - idx 19 (Tier4): gap to idx 17 = 1 != 0 -> separate Tier4 singleton!
    #   - idx 20 (Tier2): adjacent to idx 19 (Tier4, gap=0) -> MUST NOT merge with Tier4 idx 19!
    #   - idx 25 (Tier3): gap from idx 20 = 25 - 20 - 1 = 4 > cluster_gap(3) -> separate locus!
    #   - idx 30 (Tier2) on ctgA and idx 1 (Tier2) on ctgB -> MUST NOT merge across contigs!
    # Let's keep idx 1 and idx 5 away from idx 7 by setting cluster_gap=3? Wait: 7 - 5 - 1 = 1 <= 3 would merge 5 and 7!
    # Use ctgA with:
    # - idx 1 (Tier2), idx 5 (Tier3): gap=3 -> cluster 1
    # - idx 10,11,13: DF_1
    # - idx 12 (Tier2): inside DF_1 -> adjacent!
    # - idx 16 (Tier4), idx 17 (Tier4): gap=0 -> Tier4 cluster; idx 16 is adjacent (gap=2), idx 17 is NOT adjacent (gap=3)
    # - idx 19 (Tier4): gap to 17 is 1 -> separate Tier4 singleton
    # - idx 20 (Tier2): adjacent to Tier4(19) -> MUST NOT merge with Tier4(19)!
    # - idx 25 (Tier3): gap to 20 is 4 -> separate singleton
    # - idx 30 (Tier2) + ctgB_1 (Tier2): cross-contig never merges!
    # Also test upstream adjacency on ctgA_7 with custom test? We have idx 12 inside & idx 16 downstream & let's check idx 7 vs idx 5: if we don't put idx 7, or if we put idx 7 as Tier4 (gap to DF_1(10)=2 <= 2, won't merge with idx 5 Tier3)!
    # Brilliant! idx 7 as Tier4 tests upstream adjacency (gap=2) AND never merges with Tier3 idx 5!
    t2_ids = {"ctgA_1", "ctgA_12", "ctgA_20", "ctgA_30", "ctgB_1"}
    t3_ids = {"ctgA_5", "ctgA_25"}
    t4_ids = {"ctgA_7", "ctgA_16", "ctgA_17", "ctgA_19"}

    gclr_rows = []
    dp_rows = []
    for r in orfs:
        gid = r["gene_id"]
        if gid in t2_ids:
            gclr_rows.append({"hit_id": gid, "logit_Def": 9.5, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": True})
            dp_rows.append({"protein_context_id": f"{gid}|{r['contig']}|{r['start']}|{r['strand']}", "mean_log_odds": 5.0, "sd_log_odds": 0.1, "min_log_odds": 4.8, "max_log_odds": 5.2, "extra_feature_0": 1.0})
        elif gid in t3_ids:
            gclr_rows.append({"hit_id": gid, "logit_Def": 0.5, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": False})
            dp_rows.append({"protein_context_id": f"{gid}|{r['contig']}|{r['start']}|{r['strand']}", "mean_log_odds": -1.0, "sd_log_odds": 0.1, "min_log_odds": -1.2, "max_log_odds": -0.8, "extra_feature_0": 1.0})
        elif gid in t4_ids:
            gclr_rows.append({"hit_id": gid, "logit_Def": -2.0, "above_F1_thresh": True, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False})
            dp_rows.append({"protein_context_id": f"{gid}|{r['contig']}|{r['start']}|{r['strand']}", "mean_log_odds": -1.0, "sd_log_odds": 0.1, "min_log_odds": -1.2, "max_log_odds": -0.8, "extra_feature_0": 1.0})
        else:
            gclr_rows.append({"hit_id": gid, "logit_Def": -8.0, "above_F1_thresh": False, "above_FDR_1p_thresh": False, "above_FDR_0.1p_thresh": False})
            dp_rows.append({"protein_context_id": f"{gid}|{r['contig']}|{r['start']}|{r['strand']}", "mean_log_odds": -4.0, "sd_log_odds": 0.1, "min_log_odds": -4.2, "max_log_odds": -3.8, "extra_feature_0": 1.0})

    _write_geneclr(tmp_path, gclr_rows)
    _write_dp(tmp_path, dp_rows)

    cfg = dict(DEFAULTS, cluster_gap=3, adjacent_gap=2)
    run_integrate(tmp_path, cfg, sample="cluster_test")

    sys_df = pd.read_csv(
        tmp_path / "integrated" / "defense_systems_integrated.tsv",
        sep="\t",
        keep_default_na=False,
    )
    assert list(sys_df.columns) == SYSTEM_TABLE_COLUMNS

    by_sys = sys_df.set_index("system_id")
    # DF system kept intact, ordered by position, and annotated with adjacent novel genes 7, 12, 16.
    assert by_sys.loc["DF_1", "gene_ids"] == "ctgA_10,ctgA_11,ctgA_13"
    assert by_sys.loc["DF_1", "gene_names"] == "G10,G11,G13"
    assert by_sys.loc["DF_1", "adjacent_novel_genes"] == "ctgA_7,ctgA_12,ctgA_16"
    assert int(by_sys.loc["DF_1", "n_adjacent_novel"]) == 3

    novel_df = sys_df[sys_df["source"] == "Integrated_Novel"].copy()
    novel_clusters = [(r["contig"], r["tier"], r["gene_ids"]) for _, r in novel_df.iterrows()]
    assert novel_clusters == [
        ("ctgA", "Tier2_HighConf_Novel", "ctgA_1,ctgA_5"),
        ("ctgA", "Tier4_Sensitive_Candidate", "ctgA_7"),
        ("ctgA", "Tier2_HighConf_Novel", "ctgA_12"),
        ("ctgA", "Tier4_Sensitive_Candidate", "ctgA_16,ctgA_17"),
        ("ctgA", "Tier4_Sensitive_Candidate", "ctgA_19"),
        ("ctgA", "Tier2_HighConf_Novel", "ctgA_20"),
        ("ctgA", "Tier3_MediumConf_Novel", "ctgA_25"),
        ("ctgA", "Tier2_HighConf_Novel", "ctgA_30"),
        ("ctgB", "Tier2_HighConf_Novel", "ctgB_1"),
    ]


def test_missing_optional_tools_and_empty_df_systems(tmp_path: Path) -> None:
    """Verify graceful degradation when GeneCLR/DP are missing, DF systems empty, or DF missing."""
    orfs = _make_orf_rows("ctg1", 5)
    _write_orfs(tmp_path, orfs)
    # Empty DF systems and genes, 1 solo HMM hit on ctg1_3.
    _write_df(
        tmp_path,
        genes_rows=[],
        systems_rows=[],
        hmmer_rows=[
            {
                "hit_id": "ctg1_3", "replicon": "ctg1", "hit_pos": 3, "hit_sequence_length": 20,
                "gene_name": "Solo__HMM", "i_eval": 1e-10, "hit_score": 60.0,
                "hit_profile_cov": 0.9, "hit_seq_cov": 0.9,
            }
        ],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = run_integrate(tmp_path, dict(DEFAULTS), sample="df_only")

    assert len(caught) >= 2
    assert summary["tool_missing"]["geneclr"] is True
    assert summary["tool_missing"]["defensepredictor"] is True
    assert summary["tool_missing"]["defensefinder"] is False
    assert summary["n_df_systems"] == 0
    assert summary["n_novel_loci"] == 1
    assert summary["tier_counts"]["Tier3_MediumConf_Novel"] == 1
    assert not (tmp_path / "integrated" / "defense_loci.fna").exists()

    # Missing DF file must crash clearly.
    (tmp_path / "raw" / "defensefinder" / "df_hmmer.tsv").unlink()
    with pytest.raises(FileNotFoundError, match="df_hmmer.tsv"):
        run_integrate(tmp_path, dict(DEFAULTS))


def test_real_ihe3034_with_synthetic_ml_and_df_only(tmp_path: Path) -> None:
    """Run end-to-end on copied IHE3034 prep + DF outputs (both synthetic ML and DF-only)."""
    if not REAL_IHE_DIR.exists():
        pytest.skip("Real IHE3034 test_runs directory unavailable")

    def _setup_copy(dest: Path) -> None:
        (dest / "prep").mkdir(parents=True, exist_ok=True)
        (dest / "raw" / "defensefinder").mkdir(parents=True, exist_ok=True)
        for fname in ("orfs.tsv", "genome.gff"):
            shutil.copy(REAL_IHE_DIR / "prep" / fname, dest / "prep" / fname)
        for kind in ("genes", "systems", "hmmer"):
            shutil.copy(
                REAL_IHE_DIR / "dev" / "df" / f"proteins_defense_finder_{kind}.tsv",
                dest / "raw" / "defensefinder" / f"df_{kind}.tsv",
            )

    # 1) Copy real DF + prep, run with DF only (GeneCLR & DP missing).
    df_only_dir = tmp_path / "ihe_df_only"
    _setup_copy(df_only_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_df = run_integrate(df_only_dir, dict(DEFAULTS), sample="IHE3034_df_only")

    assert s_df["total_orfs"] == 4816
    assert s_df["n_df_systems"] == 10
    assert s_df["tier_counts"]["Tier1_Known_System"] == 23
    assert s_df["tier_counts"]["Tier3_MediumConf_Novel"] == 66
    assert s_df["tool_missing"]["geneclr"] is True
    assert s_df["tool_missing"]["defensepredictor"] is True
    assert (df_only_dir / "integrated" / "defense_loci.fna").exists()

    # 2) Copy real DF + prep + synthetic GeneCLR & DP scores.
    full_dir = tmp_path / "ihe_full"
    _setup_copy(full_dir)
    orfs = pd.read_csv(full_dir / "prep" / "orfs.tsv", sep="\t", dtype={"gene_id": str, "contig": str})
    rng = np.random.default_rng(42)
    gclr_logits = rng.normal(loc=-7.0, scale=1.0, size=len(orfs))
    dp_logits = rng.normal(loc=-3.0, scale=0.8, size=len(orfs))

    # Plant strong hits near DF system at idx 864..870 (862, 863, 867) and isolated loci (100, 102, 2000).
    for idx_val, g_val, d_val in [
        (862, 9.0, 4.5),
        (863, 1.0, 3.0),
        (867, 8.5, 4.2),
        (100, 9.2, 5.1),
        (102, 0.5, 2.5),
        (2000, -3.5, 0.3),
    ]:
        pos = orfs.index[orfs["idx"] == idx_val][0]
        gclr_logits[pos] = g_val
        dp_logits[pos] = d_val

    gclr_df = pd.DataFrame({
        "hit_id": orfs["gene_id"],
        "logit_Def": gclr_logits,
        "above_F1_thresh": gclr_logits >= -4.74219,
        "above_FDR_1p_thresh": gclr_logits >= -0.742188,
        "above_FDR_0.1p_thresh": gclr_logits >= 8.17708,
    })
    (full_dir / "raw" / "geneclr").mkdir(parents=True, exist_ok=True)
    gclr_df.to_csv(full_dir / "raw" / "geneclr" / "geneclr.tsv", sep="\t", index=False)

    # Omit 5 random non-planted genes from DP to verify LEFT JOIN robustness.
    dp_keep = orfs.iloc[5:].copy()
    dp_pos = dp_logits[5:]
    dp_df = pd.DataFrame({
        "protein_context_id": (
            dp_keep["gene_id"] + "|" + dp_keep["contig"] + "|"
            + dp_keep["start"].astype(str) + "|" + dp_keep["strand"]
        ),
        "mean_log_odds": dp_pos,
        "sd_log_odds": 0.2,
        "min_log_odds": dp_pos - 0.4,
        "max_log_odds": dp_pos + 0.4,
        "extra_col": 0.0,
    })
    (full_dir / "raw" / "defensepredictor").mkdir(parents=True, exist_ok=True)
    dp_df.to_csv(full_dir / "raw" / "defensepredictor" / "defense_predictor.csv", index=False)

    s_full = run_integrate(full_dir, dict(DEFAULTS), sample="IHE3034_synth")
    assert s_full["total_orfs"] == 4816
    assert s_full["n_df_systems"] == 10
    assert s_full["tool_missing"]["geneclr"] is False
    assert s_full["tool_missing"]["defensepredictor"] is False

    out_dir = full_dir / "integrated"
    genes_out = pd.read_csv(out_dir / "all_genes_integrated.tsv", sep="\t", keep_default_na=False)
    sys_out = pd.read_csv(out_dir / "defense_systems_integrated.tsv", sep="\t", keep_default_na=False)
    cand_out = pd.read_csv(out_dir / "defense_genes_all_candidates.tsv", sep="\t", keep_default_na=False)

    assert len(genes_out) == 4816
    assert len(cand_out) == s_full["total_candidates"]
    assert "sequence" in cand_out.columns

    # Check DF Cas system kept intact and lists adjacent planted genes 862, 863, 867.
    cas_row = sys_out.set_index("system_id").loc["NC_017628.1_CAS_Class1-Subtype-I-F_10"]
    assert cas_row["gene_ids"] == (
        "NC_017628.1_864,NC_017628.1_865,NC_017628.1_866,"
        "NC_017628.1_868,NC_017628.1_869,NC_017628.1_870"
    )
    for adj_gid in ("NC_017628.1_862", "NC_017628.1_863", "NC_017628.1_867"):
        assert adj_gid in cas_row["adjacent_novel_genes"].split(",")

    # Check FASTA, FNA, GFF3, JSON, MD, and integrate.done exist and are valid.
    faa_headers = [l for l in (out_dir / "defense_proteins.faa").read_text().splitlines() if l.startswith(">")]
    assert len(faa_headers) == len(cand_out)
    assert all(" tier=" in h and " locus=" in h and " tools=" in h for h in faa_headers)

    fna_lines = (out_dir / "defense_loci.fna").read_text().splitlines()
    fna_headers = [l for l in fna_lines if l.startswith(">")]
    assert len(fna_headers) == len(sys_out)

    gff_lines = [
        l for l in (out_dir / "defense_systems.gff3").read_text().splitlines()
        if l and not l.startswith("#")
    ]
    assert len(gff_lines) == len(sys_out) + len(cand_out)
    starts = [int(l.split("\t")[3]) for l in gff_lines]
    assert starts == sorted(starts)

    summary_disk = json.loads((out_dir / "summary.json").read_text())
    assert summary_disk == s_full
    report_text = (out_dir / "report.md").read_text()
    assert "DefenseHub Integration Report" in report_text
    assert (out_dir / "integrate.done").read_text() == "ok\n"


def test_fna_extraction_multicontig_gff3_and_zero_candidates(tmp_path: Path) -> None:
    """Verify exact nucleotide extraction, multi-contig GFF3 sorting, underscores in gene_id, and 0 candidates."""
    # Case A: multi-contig with underscores in contig name + exact nucleotide check.
    w1 = tmp_path / "multicontig"
    seq_b = "AAAA" + "CCCCGGGG" + "TTTT" * 50
    seq_a = "GGGG" + "ATGCGATC" + "AAAA" * 50
    orfs = [
        {
            "gene_id": "ctg_b_1", "contig": "ctg_b", "idx": 1, "start": 5, "end": 12,
            "strand": "-", "aa_len": 2, "partial": 0, "sequence": "MA",
        },
        {
            "gene_id": "ctg_a_1", "contig": "ctg_a", "idx": 1, "start": 5, "end": 12,
            "strand": "+", "aa_len": 2, "partial": 0, "sequence": "MK",
        },
    ]
    _write_orfs(w1, orfs, with_gff_fasta={"ctg_b": seq_b, "ctg_a": seq_a})
    _write_df(w1, genes_rows=[], systems_rows=[], hmmer_rows=[])
    _write_geneclr(w1, [
        {"hit_id": "ctg_b_1", "logit_Def": 9.0, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": True},
        {"hit_id": "ctg_a_1", "logit_Def": 9.0, "above_F1_thresh": True, "above_FDR_1p_thresh": True, "above_FDR_0.1p_thresh": True},
    ])
    _write_dp(w1, [
        {"protein_context_id": "ctg_b_1|ctg_b|5|-", "mean_log_odds": 3.0, "sd_log_odds": 0.1, "min_log_odds": 2.9, "max_log_odds": 3.1, "extra_feature_0": 0.0},
        {"protein_context_id": "ctg_a_1|ctg_a|5|+", "mean_log_odds": 3.0, "sd_log_odds": 0.1, "min_log_odds": 2.9, "max_log_odds": 3.1, "extra_feature_0": 0.0},
    ])

    summary = run_integrate(w1, dict(DEFAULTS), sample="multi")
    assert summary["total_candidates"] == 2

    # Check exact +strand nucleotide sequence slices in defense_loci.fna.
    fna_text = (w1 / "integrated" / "defense_loci.fna").read_text()
    records = {}
    cur = None
    for line in fna_text.splitlines():
        if line.startswith(">"):
            cur = line[1:].split()[0]
            records[cur] = ""
        elif cur:
            records[cur] += line.strip()
    assert records["NOVEL_ctg_a_1"] == "ATGCGATC"
    assert records["NOVEL_ctg_b_1"] == "CCCCGGGG"

    # Check GFF3 contig sorting (ctg_a before ctg_b, defense_system before CDS).
    gff_rows = [
        l.split("\t")
        for l in (w1 / "integrated" / "defense_systems.gff3").read_text().splitlines()
        if l and not l.startswith("#")
    ]
    assert [(r[0], r[2]) for r in gff_rows] == [
        ("ctg_a", "defense_system"),
        ("ctg_a", "CDS"),
        ("ctg_b", "defense_system"),
        ("ctg_b", "CDS"),
    ]

    # Case B: zero candidate genes across entire genome.
    w2 = tmp_path / "zero_cand"
    _write_orfs(w2, _make_orf_rows("ctg0", 3), with_gff_fasta={"ctg0": "A" * 500})
    _write_df(w2, genes_rows=[], systems_rows=[], hmmer_rows=[])
    _write_geneclr(w2, [])
    _write_dp(w2, [])
    s0 = run_integrate(w2, dict(DEFAULTS), sample="empty_cand")
    assert s0["total_orfs"] == 3
    assert s0["total_candidates"] == 0
    assert s0["n_total_loci"] == 0
    assert (w2 / "integrated" / "integrate.done").exists()
    assert (w2 / "integrated" / "defense_browser.html").is_file()
    launcher = w2 / "view.sh"
    assert launcher.is_file()
    assert launcher.stat().st_mode & 0o111
    assert "defensehub serve" in launcher.read_text()
    assert pd.read_csv(w2 / "integrated" / "defense_systems_integrated.tsv", sep="\t").empty
    assert pd.read_csv(w2 / "integrated" / "defense_genes_all_candidates.tsv", sep="\t").empty

