"""Stage 3: Integrate DefenseFinder, GeneCLR-DF, and DefensePredictor results."""
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TIERS = (
    "Tier1_Known_System",
    "Tier2_HighConf_Novel",
    "Tier3_MediumConf_Novel",
    "Tier4_Sensitive_Candidate",
    "Not_Candidate",
)
TIER_RANK = {tier: idx for idx, tier in enumerate(TIERS)}
TOOL_ORDER = ("DefenseFinder", "GeneCLR-DF", "DefensePredictor", "ProstT5-Foldseek")

GENE_TABLE_COLUMNS = [
    "gene_id",
    "contig",
    "idx",
    "start",
    "end",
    "strand",
    "aa_len",
    "partial",
    "df_gene_name",
    "df_sys_ids",
    "df_types",
    "df_subtypes",
    "df_hmm_best_name",
    "df_hmm_best_score",
    "df_hmm_best_ieval",
    "df_hmm_n_hits",
    "geneclr_logit",
    "geneclr_above_F1",
    "geneclr_above_FDR1",
    "geneclr_above_FDR0.1",
    "dp_mean_log_odds",
    "dp_sd",
    "dp_min",
    "dp_max",
    "dp_strict",
    "dp_standard",
    "dp_sensitive",
    "prostt5_3di_conf",
    "p5_activity",
    "p5_defense_system",
    "p5_defense_gene",
    "p5_fident",
    "p5_evalue",
    "p5_bits",
    "p5_qcov",
    "p5_tcov",
    "p5_rescue",
    "in_df_system",
    "tools_supporting",
    "n_tools_supporting",
    "tier",
    "locus_id",
    "island_dark_matter",
    "island_context",
]

CANDIDATE_TABLE_COLUMNS = GENE_TABLE_COLUMNS + ["sequence"]

SYSTEM_TABLE_COLUMNS = [
    "system_id",
    "source",
    "tier",
    "type",
    "subtype",
    "activity",
    "contig",
    "start",
    "end",
    "n_genes",
    "gene_ids",
    "gene_names",
    "supporting_tools",
    "mean_geneclr_logit",
    "max_geneclr_logit",
    "mean_dp_log_odds",
    "max_dp_log_odds",
    "adjacent_novel_genes",
    "n_adjacent_novel",
]


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Convert heterogeneous boolean-like values to a strict boolean Series."""
    if series.dtype == bool:
        return series
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0.0
    mapping = {
        "true": True,
        "1": True,
        "1.0": True,
        "yes": True,
        "false": False,
        "0": False,
        "0.0": False,
        "no": False,
    }
    return series.astype(str).str.strip().str.lower().map(mapping).fillna(False).astype(bool)


def _join_unique_nonempty(values, sep: str = ";") -> str:
    """Join unique non-empty string values preserving first-seen order."""
    items = [str(v).strip() for v in values if pd.notna(v) and str(v).strip() != ""]
    return sep.join(dict.fromkeys(items))


def _read_tsv_required(
    path: Path,
    str_cols: tuple[str, ...],
    expected_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Read a required TSV file, raising FileNotFoundError if absent."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required input file: {path}")
    dtype = {col: str for col in str_cols}
    try:
        return pd.read_csv(path, sep="\t", dtype=dtype, keep_default_na=True)
    except pd.errors.EmptyDataError:
        if expected_cols is not None:
            return pd.DataFrame(columns=expected_cols)
        raise


def _load_orfs(workdir: Path) -> pd.DataFrame:
    """Load and validate prep/orfs.tsv ordered by contig then idx."""
    orfs_path = workdir / "prep" / "orfs.tsv"
    required = ["gene_id", "contig", "idx", "start", "end", "strand", "aa_len", "partial", "sequence"]
    orfs = _read_tsv_required(orfs_path, str_cols=("gene_id", "contig", "strand", "sequence"))
    missing = [col for col in required if col not in orfs.columns]
    if missing:
        raise ValueError(f"{orfs_path} missing required columns: {missing}")

    orfs = orfs.copy()
    for int_col in ("idx", "start", "end", "aa_len", "partial"):
        orfs[int_col] = pd.to_numeric(orfs[int_col], errors="raise").astype(int)
    orfs["sequence"] = orfs["sequence"].fillna("").astype(str)
    orfs = orfs.sort_values(["contig", "idx"], kind="mergesort").reset_index(drop=True)
    return orfs


def _load_defensefinder(workdir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three DefenseFinder output tables; crash if any file is missing."""
    df_dir = workdir / "raw" / "defensefinder"
    df_genes = _read_tsv_required(
        df_dir / "df_genes.tsv",
        str_cols=("replicon", "hit_id", "gene_name", "sys_id", "type", "subtype", "activity"),
        expected_cols=["replicon", "hit_id", "gene_name", "sys_id", "type", "subtype", "activity"],
    )
    df_systems = _read_tsv_required(
        df_dir / "df_systems.tsv",
        str_cols=("sys_id", "type", "subtype", "activity", "sys_beg", "sys_end", "protein_in_syst", "name_of_profiles_in_sys"),
        expected_cols=[
            "sys_id", "type", "subtype", "activity", "sys_beg",
            "sys_end", "protein_in_syst", "genes_count", "name_of_profiles_in_sys",
        ],
    )
    df_hmmer = _read_tsv_required(
        df_dir / "df_hmmer.tsv",
        str_cols=("hit_id", "replicon", "gene_name"),
        expected_cols=["hit_id", "replicon", "hit_pos", "hit_sequence_length", "gene_name", "i_eval", "hit_score"],
    )
    return df_genes, df_systems, df_hmmer


def _load_geneclr(workdir: Path) -> tuple[pd.DataFrame | None, bool]:
    """Load optional GeneCLR-DF output; warn and return missing=True if absent."""
    path = workdir / "raw" / "geneclr" / "geneclr.tsv"
    if not path.exists():
        warnings.warn(f"GeneCLR-DF output not found at {path}; filling NaN.", stacklevel=2)
        return None, True
    try:
        df = pd.read_csv(path, sep="\t", dtype={"hit_id": str})
    except pd.errors.EmptyDataError:
        warnings.warn(f"GeneCLR-DF output at {path} is empty; filling NaN.", stacklevel=2)
        return None, True

    required = ["hit_id", "logit_Def", "above_F1_thresh", "above_FDR_1p_thresh", "above_FDR_0.1p_thresh"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")

    out = pd.DataFrame({
        "gene_id": df["hit_id"].astype(str),
        "geneclr_logit": pd.to_numeric(df["logit_Def"], errors="coerce"),
        "geneclr_above_F1": _to_bool_series(df["above_F1_thresh"]),
        "geneclr_above_FDR1": _to_bool_series(df["above_FDR_1p_thresh"]),
        "geneclr_above_FDR0.1": _to_bool_series(df["above_FDR_0.1p_thresh"]),
    })
    out = out.drop_duplicates(subset=["gene_id"], keep="first").reset_index(drop=True)
    return out, False


def _load_prostt5(workdir: Path) -> tuple[pd.DataFrame | None, bool]:
    """Load optional Stage 2d ProstT5-Foldseek whole-genome screening output."""
    path = workdir / "prostt5" / "prostt5_defense.tsv"
    if not path.exists():
        return None, True
    try:
        df = pd.read_csv(path, sep="\t", dtype={"gene_id": str})
    except pd.errors.EmptyDataError:
        return None, True
    if df.empty or "gene_id" not in df.columns:
        return None, True
    out = pd.DataFrame({
        "gene_id": df["gene_id"].astype(str),
        "prostt5_3di_conf": pd.to_numeric(df.get("prostt5_3di_conf"), errors="coerce"),
        "p5_activity": df.get("p5_activity", pd.Series("", index=df.index)).fillna("").astype(str),
        "p5_defense_system": df.get("p5_defense_system", pd.Series("", index=df.index)).fillna("").astype(str),
        "p5_defense_gene": df.get("p5_defense_gene", pd.Series("", index=df.index)).fillna("").astype(str),
        "p5_fident": pd.to_numeric(df.get("p5_fident"), errors="coerce"),
        "p5_evalue": pd.to_numeric(df.get("p5_evalue"), errors="coerce"),
        "p5_bits": pd.to_numeric(df.get("p5_bits"), errors="coerce"),
        "p5_qcov": pd.to_numeric(df.get("p5_qcov"), errors="coerce"),
        "p5_tcov": pd.to_numeric(df.get("p5_tcov"), errors="coerce"),
    })
    out = out.drop_duplicates(subset=["gene_id"], keep="first").reset_index(drop=True)
    return out, False


def _load_defensepredictor(workdir: Path) -> tuple[pd.DataFrame | None, bool]:
    """Load optional DefensePredictor CSV; warn and return missing=True if absent."""
    path = workdir / "raw" / "defensepredictor" / "defense_predictor.csv"
    if not path.exists():
        warnings.warn(f"DefensePredictor output not found at {path}; filling NaN.", stacklevel=2)
        return None, True

    needed = ["protein_context_id", "mean_log_odds", "sd_log_odds", "min_log_odds", "max_log_odds"]
    try:
        header = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError:
        warnings.warn(f"DefensePredictor output at {path} is empty; filling NaN.", stacklevel=2)
        return None, True

    missing = [c for c in needed if c not in header.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")

    df = pd.read_csv(path, usecols=needed, dtype={"protein_context_id": str})
    if df.empty:
        return pd.DataFrame(columns=["gene_id", "dp_mean_log_odds", "dp_sd", "dp_min", "dp_max"]), False

    out = pd.DataFrame({
        "gene_id": df["protein_context_id"].astype(str).str.split("|", n=1).str[0],
        "dp_mean_log_odds": pd.to_numeric(df["mean_log_odds"], errors="coerce"),
        "dp_sd": pd.to_numeric(df["sd_log_odds"], errors="coerce"),
        "dp_min": pd.to_numeric(df["min_log_odds"], errors="coerce"),
        "dp_max": pd.to_numeric(df["max_log_odds"], errors="coerce"),
    })
    out = out.drop_duplicates(subset=["gene_id"], keep="first").reset_index(drop=True)
    return out, False


def _load_prostt5(workdir: Path) -> tuple[pd.DataFrame | None, bool]:
    """Load optional Stage 2d ProstT5-Foldseek whole-genome screening output."""
    path = workdir / "prostt5" / "prostt5_defense.tsv"
    if not path.exists():
        return None, True
    try:
        df = pd.read_csv(path, sep="\t", dtype={"gene_id": str})
    except pd.errors.EmptyDataError:
        return None, True
    if df.empty or "gene_id" not in df.columns:
        return None, True
    out = pd.DataFrame({
        "gene_id": df["gene_id"].astype(str),
        "prostt5_3di_conf": pd.to_numeric(df.get("prostt5_3di_conf"), errors="coerce"),
        "p5_activity": df.get("p5_activity", pd.Series("", index=df.index)).fillna("").astype(str),
        "p5_defense_system": df.get("p5_defense_system", pd.Series("", index=df.index)).fillna("").astype(str),
        "p5_defense_gene": df.get("p5_defense_gene", pd.Series("", index=df.index)).fillna("").astype(str),
        "p5_fident": pd.to_numeric(df.get("p5_fident"), errors="coerce"),
        "p5_evalue": pd.to_numeric(df.get("p5_evalue"), errors="coerce"),
        "p5_bits": pd.to_numeric(df.get("p5_bits"), errors="coerce"),
        "p5_qcov": pd.to_numeric(df.get("p5_qcov"), errors="coerce"),
        "p5_tcov": pd.to_numeric(df.get("p5_tcov"), errors="coerce"),
    })
    out = out.drop_duplicates(subset=["gene_id"], keep="first").reset_index(drop=True)
    return out, False


def _load_genome_fasta_from_gff(workdir: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Extract contig sequences (if ##FASTA exists) and sequence-region lengths from prep/genome.gff."""
    gff_path = workdir / "prep" / "genome.gff"
    contig_seqs: dict[str, str] = {}
    seq_lengths: dict[str, int] = {}
    if not gff_path.exists():
        return contig_seqs, seq_lengths

    in_fasta = False
    cur_name: str | None = None
    cur_parts: list[str] = []
    with open(gff_path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if not in_fasta:
                if line == "##FASTA":
                    in_fasta = True
                elif line.startswith("##sequence-region"):
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            seq_lengths[parts[1]] = int(parts[3])
                        except ValueError:
                            pass
            else:
                if line.startswith(">"):
                    if cur_name is not None:
                        contig_seqs[cur_name] = "".join(cur_parts).upper()
                    cur_name = line[1:].split()[0]
                    cur_parts = []
                elif cur_name is not None and line.strip():
                    cur_parts.append(line.strip())
    if cur_name is not None:
        contig_seqs[cur_name] = "".join(cur_parts).upper()

    for name, seq in contig_seqs.items():
        seq_lengths.setdefault(name, len(seq))
    return contig_seqs, seq_lengths


def _aggregate_df_genes(df_genes: pd.DataFrame) -> pd.DataFrame:
    """Aggregate DefenseFinder gene table to one row per hit_id."""
    if df_genes.empty:
        return pd.DataFrame(columns=["gene_id", "df_gene_name", "df_sys_ids", "df_types", "df_subtypes"])

    grouped = (
        df_genes.groupby("hit_id", sort=False)
        .agg(
            df_gene_name=("gene_name", lambda s: _join_unique_nonempty(s, ";")),
            df_sys_ids=("sys_id", lambda s: _join_unique_nonempty(s, ";")),
            df_types=("type", lambda s: _join_unique_nonempty(s, ";")),
            df_subtypes=("subtype", lambda s: _join_unique_nonempty(s, ";")),
        )
        .reset_index()
        .rename(columns={"hit_id": "gene_id"})
    )
    return grouped


def _aggregate_df_hmmer(df_hmmer: pd.DataFrame) -> pd.DataFrame:
    """Aggregate DefenseFinder raw HMMER hits, keeping the highest-scoring hit per hit_id."""
    if df_hmmer.empty:
        return pd.DataFrame(
            columns=["gene_id", "df_hmm_best_name", "df_hmm_best_score", "df_hmm_best_ieval", "df_hmm_n_hits"]
        )

    work = df_hmmer.copy()
    work["hit_score"] = pd.to_numeric(work["hit_score"], errors="coerce")
    work["i_eval"] = pd.to_numeric(work["i_eval"], errors="coerce")
    work = work.sort_values(
        by=["hit_score", "i_eval"],
        ascending=[False, True],
        na_position="last",
        kind="mergesort",
    )
    counts = work.groupby("hit_id", sort=False).size().rename("df_hmm_n_hits")
    best = work.groupby("hit_id", sort=False).first()[["gene_name", "hit_score", "i_eval"]]
    out = best.join(counts).reset_index().rename(
        columns={
            "hit_id": "gene_id",
            "gene_name": "df_hmm_best_name",
            "hit_score": "df_hmm_best_score",
            "i_eval": "df_hmm_best_ieval",
        }
    )
    out["df_hmm_best_name"] = out["df_hmm_best_name"].fillna("").astype(str)
    out["df_hmm_n_hits"] = out["df_hmm_n_hits"].astype(int)
    return out


def _collect_df_system_gene_ids(df_genes: pd.DataFrame, df_systems: pd.DataFrame) -> set[str]:
    """Collect all gene_ids belonging to any DefenseFinder system."""
    ids: set[str] = set()
    if not df_genes.empty:
        ids.update(g for g in df_genes["hit_id"].dropna().astype(str) if g)
    if not df_systems.empty and "protein_in_syst" in df_systems.columns:
        for cell in df_systems["protein_in_syst"].dropna().astype(str):
            for gid in cell.split(","):
                gid = gid.strip()
                if gid:
                    ids.add(gid)
    return ids


def _build_gene_table(
    orfs: pd.DataFrame,
    df_genes: pd.DataFrame,
    df_systems: pd.DataFrame,
    df_hmmer: pd.DataFrame,
    geneclr_df: pd.DataFrame | None,
    dp_df: pd.DataFrame | None,
    cfg: dict,
    prostt5_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-join all tool outputs onto orfs and compute support flags and tiers."""
    df_genes_agg = _aggregate_df_genes(df_genes)
    df_hmm_agg = _aggregate_df_hmmer(df_hmmer)

    genes = orfs.merge(df_genes_agg, on="gene_id", how="left")
    genes = genes.merge(df_hmm_agg, on="gene_id", how="left")

    for str_col in ("df_gene_name", "df_sys_ids", "df_types", "df_subtypes", "df_hmm_best_name"):
        genes[str_col] = genes[str_col].fillna("").astype(str)
    for num_col in ("df_hmm_best_score", "df_hmm_best_ieval"):
        genes[num_col] = pd.to_numeric(genes[num_col], errors="coerce")
    genes["df_hmm_n_hits"] = pd.to_numeric(genes["df_hmm_n_hits"], errors="coerce").fillna(0).astype(int)

    if geneclr_df is not None:
        genes = genes.merge(geneclr_df, on="gene_id", how="left")
        genes["geneclr_logit"] = pd.to_numeric(genes["geneclr_logit"], errors="coerce")
        for col in ("geneclr_above_F1", "geneclr_above_FDR1", "geneclr_above_FDR0.1"):
            genes[col] = genes[col].isin([True])
    else:
        genes["geneclr_logit"] = np.nan
        genes["geneclr_above_F1"] = False
        genes["geneclr_above_FDR1"] = False
        genes["geneclr_above_FDR0.1"] = False

    if dp_df is not None:
        genes = genes.merge(dp_df, on="gene_id", how="left")
        for col in ("dp_mean_log_odds", "dp_sd", "dp_min", "dp_max"):
            genes[col] = pd.to_numeric(genes[col], errors="coerce")
    else:
        genes["dp_mean_log_odds"] = np.nan
        genes["dp_sd"] = np.nan
        genes["dp_min"] = np.nan
        genes["dp_max"] = np.nan

    dp_strict_thr = float(cfg.get("dp_strict", 4.0))
    dp_standard_thr = float(cfg.get("dp_standard", 2.0))
    dp_sensitive_thr = float(cfg.get("dp_sensitive", 0.0))

    genes["dp_strict"] = (genes["dp_mean_log_odds"] >= dp_strict_thr).astype(bool)
    genes["dp_standard"] = (genes["dp_mean_log_odds"] >= dp_standard_thr).astype(bool)
    genes["dp_sensitive"] = (genes["dp_mean_log_odds"] >= dp_sensitive_thr).astype(bool)

    df_system_gene_ids = _collect_df_system_gene_ids(df_genes, df_systems)
    genes["in_df_system"] = genes["gene_id"].isin(df_system_gene_ids)

    # Merge optional Stage 2d ProstT5-Foldseek whole-genome screening results
    if prostt5_df is not None:
        genes = genes.merge(prostt5_df, on="gene_id", how="left")
        for scol in ("p5_activity", "p5_defense_system", "p5_defense_gene"):
            genes[scol] = genes[scol].fillna("").astype(str)
        for ncol in ("prostt5_3di_conf", "p5_fident", "p5_evalue", "p5_bits", "p5_qcov", "p5_tcov"):
            genes[ncol] = pd.to_numeric(genes[ncol], errors="coerce")
    else:
        genes["prostt5_3di_conf"] = np.nan
        genes["p5_activity"] = ""
        genes["p5_defense_system"] = ""
        genes["p5_defense_gene"] = ""
        for ncol in ("p5_fident", "p5_evalue", "p5_bits", "p5_qcov", "p5_tcov"):
            genes[ncol] = np.nan

    # Per-tool standard and sensitive support masks.
    df_support_std = genes["in_df_system"] | (genes["df_hmm_n_hits"] > 0)
    df_support_sens = df_support_std

    gclr_strict = genes["geneclr_above_FDR0.1"]
    gclr_std = genes["geneclr_above_FDR1"] | gclr_strict
    gclr_sens = genes["geneclr_above_F1"] | gclr_std

    dp_std = genes["dp_standard"] | genes["dp_strict"]
    dp_sens = genes["dp_sensitive"] | dp_std

    # Self-calibrating ProstT5-Foldseek structural rescue mask:
    # Strong 3Di+AA alignment + non-promiscuous target (<= max_target_hits in missed ORFs) + no solo Antitoxins.
    p5_ev_thr = float(cfg.get("prostt5_rescue_evalue", 1e-12))
    p5_bits_thr = float(cfg.get("prostt5_rescue_bits", 150.0))
    p5_cov_thr = float(cfg.get("prostt5_rescue_cov", 0.70))
    p5_max_hits = int(cfg.get("prostt5_max_target_hits", 3))

    p5_strong = (
        genes["p5_evalue"].notna()
        & (genes["p5_evalue"] <= p5_ev_thr)
        & (genes["p5_bits"] >= p5_bits_thr)
        & (genes["p5_qcov"] >= p5_cov_thr)
        & (genes["p5_tcov"] >= p5_cov_thr)
        & (genes["p5_defense_gene"] != "")
    )
    three_tool_sens = df_support_sens | gclr_sens | dp_sens
    # Identify promiscuous housekeeping folds by counting hits among genes missed by the 3 primary tools
    missed_strong_targets = genes.loc[p5_strong & (~three_tool_sens), "p5_defense_gene"]
    target_counts = missed_strong_targets.value_counts()
    promiscuous_targets = set(target_counts[target_counts > p5_max_hits].index)

    p5_non_promisc = p5_strong & (~genes["p5_defense_gene"].isin(promiscuous_targets))
    # Identify genes with an adjacent ProstT5 strong hit (<= 2 ORFs apart on same contig)
    p5_coords = set(zip(genes.loc[p5_non_promisc, "contig"], genes.loc[p5_non_promisc, "idx"]))
    has_p5_neighbor = pd.Series(
        [
            any((ctg, idx + d) in p5_coords for d in (-2, -1, 1, 2))
            for ctg, idx in zip(genes["contig"], genes["idx"])
        ],
        index=genes.index,
        dtype=bool,
    )
    is_solo_antitoxin = (
        genes["p5_defense_gene"].str.contains("Antitoxin", case=False, na=False)
        & (~has_p5_neighbor)
    )
    p5_support = p5_non_promisc & (~is_solo_antitoxin)
    genes["p5_rescue"] = (p5_support & (~three_tool_sens)).astype(bool)

    # Supporting tool list (at least sensitive level) in canonical order.
    tool_masks = [
        ("DefenseFinder", df_support_sens.to_numpy()),
        ("GeneCLR-DF", gclr_sens.to_numpy()),
        ("DefensePredictor", dp_sens.to_numpy()),
        ("ProstT5-Foldseek", p5_support.to_numpy()),
    ]
    tools_col = []
    n_tools_col = []
    for i in range(len(genes)):
        active = [name for name, mask in tool_masks if mask[i]]
        tools_col.append(";".join(active))
        n_tools_col.append(len(active))
    genes["tools_supporting"] = tools_col
    genes["n_tools_supporting"] = n_tools_col

    n_std = df_support_std.astype(int) + gclr_std.astype(int) + dp_std.astype(int)
    n_sens = df_support_sens.astype(int) + gclr_sens.astype(int) + dp_sens.astype(int) + p5_support.astype(int)

    tier_conditions = [
        genes["in_df_system"],
        gclr_strict | genes["dp_strict"] | (n_std >= 2),
        n_std == 1,
        n_sens >= 1,
    ]
    genes["tier"] = np.select(tier_conditions, TIERS[:4], default="Not_Candidate")
    genes["locus_id"] = ""

    # Preserve canonical sort order.
    genes = genes.sort_values(["contig", "idx"], kind="mergesort").reset_index(drop=True)
    return genes


def _annotate_island_dark_matter(genes_df: pd.DataFrame) -> pd.DataFrame:
    """Flag non-candidate ORFs embedded in or flanking defense islands (guilt-by-association).

    Criterion A: 1..6 consecutive Not_Candidate ORFs strictly sandwiched between two defense
    candidates on the same contig, where >=1 bounding candidate is Tier1 or Tier2.
    Criterion B: Not_Candidate ORF within <=4 ORFs of a Tier1 DefenseFinder gene that carries a
    sub-threshold ProstT5 hit (E<=1e-3, qcov>=0.5, tcov>=0.5), expanded across tightly spaced
    co-directional operon mates (same strand, intergenic gap <=150 bp).
    """
    out = genes_df.copy()
    if out.empty:
        out["island_dark_matter"] = pd.Series(dtype=bool)
        out["island_context"] = pd.Series(dtype=str)
        return out

    idm_reason: dict[str, str] = {}
    for _ctg, grp in out.groupby("contig", sort=False):
        rows = grp.sort_values("idx", kind="mergesort").to_dict("records")
        n = len(rows)
        is_cand = [r["tier"] != "Not_Candidate" for r in rows]
        is_anchor = [r["tier"] in ("Tier1_Known_System", "Tier2_HighConf_Novel") for r in rows]

        def _neighbor_label(pos: int) -> str:
            r = rows[pos]
            if r.get("df_types"):
                return str(r["df_types"])
            if r.get("p5_defense_system") and r["tier"] != "Not_Candidate":
                return str(r["p5_defense_system"])
            return str(r["tier"]).replace("_System", "").replace("_Novel", "")

        # Criterion A: Sandwiched between candidates (>=1 Tier1/Tier2 anchor)
        i = 0
        while i < n:
            if not is_cand[i]:
                j = i
                while j < n and not is_cand[j]:
                    j += 1
                if 1 <= (j - i) <= 6 and i > 0 and j < n and (is_anchor[i - 1] or is_anchor[j]):
                    ctx_parts = []
                    if is_anchor[i - 1]:
                        ctx_parts.append(_neighbor_label(i - 1))
                    if is_anchor[j]:
                        ctx_parts.append(_neighbor_label(j))
                    ctx = f"Between_Defense_Loci ({';'.join(dict.fromkeys(ctx_parts))})"
                    for k in range(i, j):
                        idm_reason[str(rows[k]["gene_id"])] = ctx
                i = j
            else:
                i += 1

        # Criterion B: Flanking Tier1 DF system + sub-threshold ProstT5 hit + tight co-directional operon
        t1_pos = [idx for idx, r in enumerate(rows) if r["tier"] == "Tier1_Known_System"]
        for k, r in enumerate(rows):
            if is_cand[k]:
                continue
            near_t1 = [tp for tp in t1_pos if abs(k - tp) <= 4]
            if not near_t1:
                continue
            ev = r.get("p5_evalue", np.nan)
            qc = r.get("p5_qcov", np.nan)
            tc = r.get("p5_tcov", np.nan)
            if pd.notna(ev) and float(ev) <= 1e-3 and pd.notna(qc) and float(qc) >= 0.5 and pd.notna(tc) and float(tc) >= 0.5:
                anchor_lbl = _neighbor_label(near_t1[0])
                p5_sys = str(r.get("p5_defense_system") or "")
                ctx = f"Flanking_DF_Island+WeakP5 ({anchor_lbl}; p5={p5_sys})"
                gid = str(r["gene_id"])
                if gid not in idm_reason:
                    idm_reason[gid] = ctx
                else:
                    idm_reason[gid] = f"{idm_reason[gid]} + WeakP5({p5_sys})"
                for step in (-1, 1):
                    cur = k
                    while 0 <= cur + step < n and not is_cand[cur + step]:
                        nxt = cur + step
                        if rows[nxt]["strand"] != rows[cur]["strand"]:
                            break
                        gap = (
                            int(rows[nxt]["start"]) - int(rows[cur]["end"])
                            if step == 1
                            else int(rows[cur]["start"]) - int(rows[nxt]["end"])
                        )
                        if gap > 150:
                            break
                        ngid = str(rows[nxt]["gene_id"])
                        idm_reason.setdefault(ngid, ctx)
                        cur = nxt

    out["island_dark_matter"] = out["gene_id"].astype(str).isin(idm_reason)
    out["island_context"] = out["gene_id"].astype(str).map(lambda g: idm_reason.get(g, ""))
    return out


def _safe_mean_max(values: list[float]) -> tuple[float, float]:
    """Compute mean and max over finite floats without emitting All-NaN warnings."""
    finite = [float(v) for v in values if pd.notna(v) and np.isfinite(v)]
    if not finite:
        return np.nan, np.nan
    arr = np.asarray(finite, dtype=float)
    return float(arr.mean()), float(arr.max())


def _collect_locus_tools(member_rows: list[dict]) -> str:
    """Union tools_supporting across member genes in canonical TOOL_ORDER."""
    present: set[str] = set()
    for row in member_rows:
        for tool in str(row["tools_supporting"]).split(";"):
            tool = tool.strip()
            if tool:
                present.add(tool)
    return ";".join(t for t in TOOL_ORDER if t in present)


def _summarize_locus_metrics(member_rows: list[dict]) -> dict:
    """Compute coordinates, member gene_ids, supporting tools, and score summaries."""
    contigs = [str(r["contig"]) for r in member_rows]
    contig = contigs[0]
    if len(set(contigs)) > 1:
        raise ValueError(f"Locus spans multiple contigs: {sorted(set(contigs))}")
    gclr_mean, gclr_max = _safe_mean_max([r["geneclr_logit"] for r in member_rows])
    dp_mean, dp_max = _safe_mean_max([r["dp_mean_log_odds"] for r in member_rows])
    return {
        "contig": contig,
        "start": min(int(r["start"]) for r in member_rows),
        "end": max(int(r["end"]) for r in member_rows),
        "n_genes": len(member_rows),
        "gene_ids": ",".join(str(r["gene_id"]) for r in member_rows),
        "supporting_tools": _collect_locus_tools(member_rows),
        "mean_geneclr_logit": gclr_mean,
        "max_geneclr_logit": gclr_max,
        "mean_dp_log_odds": dp_mean,
        "max_dp_log_odds": dp_max,
    }


def _cluster_by_orf_gap(sorted_rows: list[dict], max_gap: int) -> list[list[dict]]:
    """Group contig-sorted candidate gene dicts when intervening ORFs <= max_gap."""
    if not sorted_rows:
        return []
    clusters: list[list[dict]] = [[sorted_rows[0]]]
    for row in sorted_rows[1:]:
        intervening = int(row["idx"]) - int(clusters[-1][-1]["idx"]) - 1
        if intervening <= max_gap:
            clusters[-1].append(row)
        else:
            clusters.append([row])
    return clusters


def _build_systems_table(
    genes_df: pd.DataFrame,
    df_systems: pd.DataFrame,
    df_genes: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble DF systems and novel candidate loci, and write locus_id back to genes_df."""
    cluster_gap = int(cfg.get("cluster_gap", 3))
    adjacent_gap = int(cfg.get("adjacent_gap", 2))

    gene_lookup: dict[str, dict] = {
        str(row["gene_id"]): row for row in genes_df.to_dict(orient="records")
    }

    # Map (sys_id, hit_id) -> gene_name from df_genes for positional gene_names in DF systems.
    df_gene_name_map: dict[tuple[str, str], str] = {}
    sys_to_df_genes: dict[str, list[str]] = {}
    if not df_genes.empty:
        for _, r in df_genes.iterrows():
            sid = str(r["sys_id"]).strip()
            hid = str(r["hit_id"]).strip()
            gname = str(r["gene_name"]).strip() if pd.notna(r["gene_name"]) else ""
            sys_to_df_genes.setdefault(sid, []).append(hid)
            if (sid, hid) not in df_gene_name_map and gname:
                df_gene_name_map[(sid, hid)] = gname

    # Collect non-DF-system candidate genes per contig for adjacency annotation and clustering.
    novel_candidates = genes_df[
        (~genes_df["in_df_system"]) & (genes_df["tier"] != "Not_Candidate")
    ].copy()
    novel_by_contig: dict[str, list[dict]] = {}
    for row in novel_candidates.to_dict(orient="records"):
        novel_by_contig.setdefault(str(row["contig"]), []).append(row)
    for contig in novel_by_contig:
        novel_by_contig[contig].sort(key=lambda r: int(r["idx"]))

    locus_rows: list[dict] = []
    gene_to_loci: dict[str, list[str]] = {}

    # 1. DefenseFinder known systems, kept intact and ordered by position.
    if not df_systems.empty:
        for _, sys_row in df_systems.iterrows():
            sys_id = str(sys_row["sys_id"]).strip()
            raw_proteins = (
                [p.strip() for p in str(sys_row["protein_in_syst"]).split(",") if p.strip()]
                if pd.notna(sys_row.get("protein_in_syst"))
                else []
            )
            if not raw_proteins:
                raw_proteins = list(dict.fromkeys(sys_to_df_genes.get(sys_id, [])))
            if not raw_proteins:
                raise ValueError(f"DefenseFinder system {sys_id} has no member proteins")

            missing_orfs = [gid for gid in raw_proteins if gid not in gene_lookup]
            if missing_orfs:
                raise ValueError(
                    f"DefenseFinder system {sys_id} references unknown gene_id(s): {missing_orfs}"
                )

            member_rows = sorted(
                (gene_lookup[gid] for gid in dict.fromkeys(raw_proteins)),
                key=lambda r: (str(r["contig"]), int(r["idx"])),
            )
            metrics = _summarize_locus_metrics(member_rows)
            member_gene_names = [
                df_gene_name_map.get((sys_id, str(r["gene_id"])), str(r["df_gene_name"]))
                for r in member_rows
            ]

            sys_min_idx = min(int(r["idx"]) for r in member_rows)
            sys_max_idx = max(int(r["idx"]) for r in member_rows)
            adj_genes = []
            for cand in novel_by_contig.get(metrics["contig"], []):
                g_idx = int(cand["idx"])
                # Intervening ORFs between candidate and system span [sys_min_idx, sys_max_idx].
                gap = max(0, max(sys_min_idx - g_idx, g_idx - sys_max_idx) - 1)
                if gap <= adjacent_gap:
                    adj_genes.append(str(cand["gene_id"]))

            locus_rows.append({
                "system_id": sys_id,
                "source": "DefenseFinder",
                "tier": "Tier1_Known_System",
                "type": str(sys_row["type"]) if pd.notna(sys_row["type"]) else "",
                "subtype": str(sys_row["subtype"]) if pd.notna(sys_row["subtype"]) else "",
                "activity": str(sys_row["activity"]) if pd.notna(sys_row["activity"]) else "",
                **metrics,
                "gene_names": ",".join(member_gene_names),
                "adjacent_novel_genes": ",".join(adj_genes),
                "n_adjacent_novel": len(adj_genes),
            })
            for r in member_rows:
                gene_to_loci.setdefault(str(r["gene_id"]), []).append(sys_id)

    # 2. Novel candidates clustered separately for Tier2+3 vs Tier4 per contig.
    for contig in sorted(novel_by_contig):
        contig_cands = novel_by_contig[contig]
        t23_rows = [
            r for r in contig_cands
            if r["tier"] in ("Tier2_HighConf_Novel", "Tier3_MediumConf_Novel")
        ]
        t4_rows = [r for r in contig_cands if r["tier"] == "Tier4_Sensitive_Candidate"]

        clusters = _cluster_by_orf_gap(t23_rows, cluster_gap) + _cluster_by_orf_gap(t4_rows, 0)
        clusters.sort(key=lambda cl: (int(cl[0]["idx"]), int(cl[-1]["idx"])))

        for k, cluster in enumerate(clusters, start=1):
            sys_id = f"NOVEL_{contig}_{k}"
            best_tier = min((str(r["tier"]) for r in cluster), key=lambda t: TIER_RANK[t])
            metrics = _summarize_locus_metrics(cluster)
            hmm_names = [str(r["df_hmm_best_name"]) for r in cluster if str(r["df_hmm_best_name"])]

            locus_rows.append({
                "system_id": sys_id,
                "source": "Integrated_Novel",
                "tier": best_tier,
                "type": "Unknown",
                "subtype": "Unknown",
                "activity": "Unknown",
                **metrics,
                "gene_names": ",".join(hmm_names),
                "adjacent_novel_genes": "",
                "n_adjacent_novel": 0,
            })
            for r in cluster:
                gene_to_loci.setdefault(str(r["gene_id"]), []).append(sys_id)

    genes_out = genes_df.copy()
    genes_out["locus_id"] = [
        ";".join(gene_to_loci.get(str(gid), [])) for gid in genes_out["gene_id"]
    ]

    if locus_rows:
        systems_df = pd.DataFrame(locus_rows, columns=SYSTEM_TABLE_COLUMNS)
        systems_df = systems_df.sort_values(
            ["contig", "start", "end", "system_id"], kind="mergesort"
        ).reset_index(drop=True)
    else:
        systems_df = pd.DataFrame(columns=SYSTEM_TABLE_COLUMNS)

    # Assert complete, lossless coverage of candidate genes (tier1-4) with zero drops.
    _assert_candidate_coverage(genes_out, systems_df)
    return genes_out, systems_df


def _assert_candidate_coverage(genes_df: pd.DataFrame, systems_df: pd.DataFrame) -> None:
    """Verify every Tier1-4 gene lands in defense_systems_integrated with zero drops."""
    candidate_mask = genes_df["tier"] != "Not_Candidate"
    candidate_ids = set(genes_df.loc[candidate_mask, "gene_id"].astype(str))
    novel_ids = set(
        genes_df.loc[candidate_mask & (~genes_df["in_df_system"]), "gene_id"].astype(str)
    )

    counts: dict[str, int] = {}
    if not systems_df.empty:
        for cell in systems_df["gene_ids"].astype(str):
            for gid in cell.split(","):
                gid = gid.strip()
                if gid:
                    counts[gid] = counts.get(gid, 0) + 1

    dropped = candidate_ids - set(counts)
    if dropped:
        raise AssertionError(f"Candidate genes dropped from loci table: {sorted(dropped)}")
    leaked = set(counts) - candidate_ids
    if leaked:
        raise AssertionError(f"Non-candidate genes present in loci table: {sorted(leaked)}")

    bad_novel = [gid for gid in novel_ids if counts.get(gid, 0) != 1]
    if bad_novel:
        raise AssertionError(f"Novel candidate genes not in exactly one locus: {sorted(bad_novel)}")

    if not systems_df.empty and (genes_df["locus_id"] == "").loc[candidate_mask].any():
        raise AssertionError("Some candidate genes have an empty locus_id")


def _write_candidate_proteins_faa(cand_df: pd.DataFrame, out_path: Path) -> None:
    """Write candidate protein FASTA with tier, locus, and supporting tools metadata."""
    with open(out_path, "wt", encoding="utf-8") as fh:
        for _, row in cand_df.iterrows():
            fh.write(
                f">{row['gene_id']} tier={row['tier']} locus={row['locus_id']} "
                f"tools={row['tools_supporting']}\n{row['sequence']}\n"
            )


def _write_loci_fna(
    systems_df: pd.DataFrame,
    contig_seqs: dict[str, str],
    out_path: Path,
) -> None:
    """Write nucleotide FASTA (+ strand) for each locus region."""
    with open(out_path, "wt", encoding="utf-8") as fh:
        for _, row in systems_df.iterrows():
            contig = str(row["contig"])
            if contig not in contig_seqs:
                raise KeyError(f"Contig {contig} missing from ##FASTA in prep/genome.gff")
            start = int(row["start"])
            end = int(row["end"])
            subseq = contig_seqs[contig][start - 1 : end]
            fh.write(f">{row['system_id']} {contig}:{start}-{end}\n")
            for pos in range(0, len(subseq), 80):
                fh.write(subseq[pos : pos + 80] + "\n")


def _gff3_escape(value: str) -> str:
    """Percent-encode GFF3 column-9 reserved characters in scalar attribute values."""
    text = str(value)
    for ch, rep in (("%", "%25"), (";", "%3B"), ("=", "%3D"), ("&", "%26"), (",", "%2C"), ("\t", "%09"), ("\n", "%0A"), ("\r", "%0D")):
        text = text.replace(ch, rep)
    return text


def _gff3_escape_list(items: list[str]) -> str:
    """Format a multi-value GFF3 attribute as comma-separated escaped items."""
    return ",".join(_gff3_escape(item) for item in items if item)


def _write_gff3(
    systems_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    seq_lengths: dict[str, int],
    out_path: Path,
) -> None:
    """Write valid, 1-based, sorted GFF3 annotation track for loci and child CDS."""
    features: list[tuple[str, int, int, int, str]] = []

    for _, row in systems_df.iterrows():
        contig = str(row["contig"])
        start = int(row["start"])
        end = int(row["end"])
        sys_id = str(row["system_id"])
        tools = [t for t in str(row["supporting_tools"]).split(";") if t]
        gids = [g for g in str(row["gene_ids"]).split(",") if g]
        attrs = [
            f"ID={_gff3_escape(sys_id)}",
            f"Name={_gff3_escape(sys_id)}",
            f"tier={_gff3_escape(row['tier'])}",
            f"source={_gff3_escape(row['source'])}",
            f"type={_gff3_escape(row['type'])}",
            f"subtype={_gff3_escape(row['subtype'])}",
            f"supporting_tools={_gff3_escape_list(tools) if tools else 'none'}",
            f"gene_ids={_gff3_escape_list(gids)}",
        ]
        line = "\t".join([
            contig,
            str(row["source"]),
            "defense_system",
            str(start),
            str(end),
            ".",
            ".",
            ".",
            ";".join(attrs),
        ])
        features.append((contig, start, 0, -end, line))

    for _, row in cand_df.iterrows():
        contig = str(row["contig"])
        start = int(row["start"])
        end = int(row["end"])
        gene_id = str(row["gene_id"])
        parents = [p for p in str(row["locus_id"]).split(";") if p]
        tools = [t for t in str(row["tools_supporting"]).split(";") if t]
        attrs = [
            f"ID={_gff3_escape('cds_' + gene_id)}",
            f"Parent={_gff3_escape_list(parents)}",
            f"gene_id={_gff3_escape(gene_id)}",
            f"tier={_gff3_escape(row['tier'])}",
            f"supporting_tools={_gff3_escape_list(tools) if tools else 'none'}",
        ]
        if pd.notna(row["geneclr_logit"]):
            attrs.append(f"geneclr_logit={float(row['geneclr_logit']):.5g}")
        if pd.notna(row["dp_mean_log_odds"]):
            attrs.append(f"dp_mean_log_odds={float(row['dp_mean_log_odds']):.5g}")
        if row["df_gene_name"]:
            attrs.append(f"df_gene_name={_gff3_escape(row['df_gene_name'])}")
        if row["df_hmm_best_name"]:
            attrs.append(f"df_hmm_best_name={_gff3_escape(row['df_hmm_best_name'])}")
        line = "\t".join([
            contig,
            "DefenseHub",
            "CDS",
            str(start),
            str(end),
            ".",
            str(row["strand"]),
            "0",
            ";".join(attrs),
        ])
        features.append((contig, start, 1, -end, line))

    features.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    with open(out_path, "wt", encoding="utf-8") as fh:
        fh.write("##gff-version 3\n")
        for contig in sorted(seq_lengths):
            fh.write(f"##sequence-region {contig} 1 {seq_lengths[contig]}\n")
        for _, _, _, _, line in features:
            fh.write(line + "\n")


def _build_summary(
    genes_df: pd.DataFrame,
    systems_df: pd.DataFrame,
    cfg: dict,
    sample_name: str,
    geneclr_missing: bool,
    dp_missing: bool,
) -> dict:
    """Compute summary counts, tool overlaps, thresholds, and missing-tool flags."""
    tier_counts = {t: int((genes_df["tier"] == t).sum()) for t in TIERS}

    in_sys = genes_df["in_df_system"].to_numpy(dtype=bool)
    in_hmm = (genes_df["df_hmm_n_hits"] > 0).to_numpy(dtype=bool)
    df_std = in_sys | in_hmm
    df_sens = df_std

    gclr_strict = genes_df["geneclr_above_FDR0.1"].to_numpy(dtype=bool)
    gclr_std = genes_df["geneclr_above_FDR1"].to_numpy(dtype=bool) | gclr_strict
    gclr_sens = genes_df["geneclr_above_F1"].to_numpy(dtype=bool) | gclr_std

    dp_strict = genes_df["dp_strict"].to_numpy(dtype=bool)
    dp_std = genes_df["dp_standard"].to_numpy(dtype=bool) | dp_strict
    dp_sens = genes_df["dp_sensitive"].to_numpy(dtype=bool) | dp_std

    overlaps = {
        "DefenseFinder_only": int((df_std & ~gclr_std & ~dp_std).sum()),
        "GeneCLR-DF_only": int((~df_std & gclr_std & ~dp_std).sum()),
        "DefensePredictor_only": int((~df_std & ~gclr_std & dp_std).sum()),
        "DefenseFinder_and_GeneCLR-DF_only": int((df_std & gclr_std & ~dp_std).sum()),
        "DefenseFinder_and_DefensePredictor_only": int((df_std & ~gclr_std & dp_std).sum()),
        "GeneCLR-DF_and_DefensePredictor_only": int((~df_std & gclr_std & dp_std).sum()),
        "all_three": int((df_std & gclr_std & dp_std).sum()),
        "DefenseFinder_and_GeneCLR-DF_total": int((df_std & gclr_std).sum()),
        "DefenseFinder_and_DefensePredictor_total": int((df_std & dp_std).sum()),
        "GeneCLR-DF_and_DefensePredictor_total": int((gclr_std & dp_std).sum()),
        "any_standard": int((df_std | gclr_std | dp_std).sum()),
    }

    novel_df = systems_df[systems_df["source"] == "Integrated_Novel"] if not systems_df.empty else systems_df
    df_sys_only = systems_df[systems_df["source"] == "DefenseFinder"] if not systems_df.empty else systems_df

    return {
        "sample": sample_name,
        "total_orfs": int(len(genes_df)),
        "total_candidates": int((genes_df["tier"] != "Not_Candidate").sum()),
        "tier_counts": tier_counts,
        "tool_counts": {
            "DefenseFinder": {
                "system": int(in_sys.sum()),
                "solo_hmm": int((in_hmm & ~in_sys).sum()),
                "standard": int(df_std.sum()),
                "sensitive": int(df_sens.sum()),
            },
            "GeneCLR-DF": {
                "strict_FDR0.1": int(gclr_strict.sum()),
                "standard_FDR1": int(gclr_std.sum()),
                "sensitive_F1": int(gclr_sens.sum()),
            },
            "DefensePredictor": {
                "strict": int(dp_strict.sum()),
                "standard": int(dp_std.sum()),
                "sensitive": int(dp_sens.sum()),
            },
        },
        "standard_level_overlaps": overlaps,
        "n_df_systems": int(len(df_sys_only)),
        "n_novel_loci": int(len(novel_df)),
        "n_novel_tier2_loci": int((novel_df["tier"] == "Tier2_HighConf_Novel").sum()) if len(novel_df) else 0,
        "n_novel_tier3_loci": int((novel_df["tier"] == "Tier3_MediumConf_Novel").sum()) if len(novel_df) else 0,
        "n_novel_tier4_loci": int((novel_df["tier"] == "Tier4_Sensitive_Candidate").sum()) if len(novel_df) else 0,
        "n_total_loci": int(len(systems_df)),
        "thresholds": {
            "dp_strict": float(cfg.get("dp_strict", 4.0)),
            "dp_standard": float(cfg.get("dp_standard", 2.0)),
            "dp_sensitive": float(cfg.get("dp_sensitive", 0.0)),
            "cluster_gap": int(cfg.get("cluster_gap", 3)),
            "adjacent_gap": int(cfg.get("adjacent_gap", 2)),
        },
        "tool_missing": {
            "defensefinder": False,
            "geneclr": bool(geneclr_missing),
            "defensepredictor": bool(dp_missing),
        },
    }


def _fmt_num(val) -> str:
    """Format an optional float concisely for Markdown display."""
    if pd.isna(val) or not np.isfinite(val):
        return "NA"
    return f"{float(val):.3f}"


def _novel_sort_score(row: pd.Series) -> float:
    """Rank score for novel loci: maximum available ML score (or -inf)."""
    vals = [
        float(v)
        for v in (row["max_geneclr_logit"], row["max_dp_log_odds"])
        if pd.notna(v) and np.isfinite(v)
    ]
    return max(vals) if vals else float("-inf")


def _write_report_md(summary: dict, systems_df: pd.DataFrame, out_path: Path) -> None:
    """Write a human-readable Markdown summary report."""
    total_orfs = summary["total_orfs"]
    lines = [
        f"# DefenseHub Integration Report: {summary['sample']}",
        "",
        "## Overview",
        f"- **Sample**: `{summary['sample']}`",
        f"- **Total ORFs**: {total_orfs}",
        f"- **Total Candidate Genes (Tier 1-4)**: {summary['total_candidates']}",
        f"- **DefenseFinder Known Systems**: {summary['n_df_systems']}",
        f"- **Novel Candidate Loci**: {summary['n_novel_loci']} "
        f"(Tier2: {summary['n_novel_tier2_loci']}, Tier3: {summary['n_novel_tier3_loci']}, "
        f"Tier4: {summary['n_novel_tier4_loci']})",
        f"- **Thresholds**: `dp_strict={summary['thresholds']['dp_strict']}`, "
        f"`dp_standard={summary['thresholds']['dp_standard']}`, "
        f"`dp_sensitive={summary['thresholds']['dp_sensitive']}`, "
        f"`cluster_gap={summary['thresholds']['cluster_gap']}`, "
        f"`adjacent_gap={summary['thresholds']['adjacent_gap']}`",
    ]

    missing_tools = [k for k, is_miss in summary["tool_missing"].items() if is_miss]
    if missing_tools:
        lines.append(f"- **Missing Tool Outputs (filled with NaN)**: {', '.join(missing_tools)}")

    lines.extend([
        "",
        "## Gene Tier Counts",
        "| Tier | Count | Percent of ORFs |",
        "|---|---:|---:|",
    ])
    for tier in TIERS:
        cnt = summary["tier_counts"][tier]
        pct = (100.0 * cnt / total_orfs) if total_orfs else 0.0
        lines.append(f"| {tier} | {cnt} | {pct:.2f}% |")

    tc = summary["tool_counts"]
    lines.extend([
        "",
        "## Per-Tool Support Counts",
        "| Tool | Strict / System | Standard | Sensitive | Notes |",
        "|---|---:|---:|---:|---|",
        f"| DefenseFinder | {tc['DefenseFinder']['system']} | {tc['DefenseFinder']['standard']} | "
        f"{tc['DefenseFinder']['sensitive']} | solo_hmm={tc['DefenseFinder']['solo_hmm']} |",
        f"| GeneCLR-DF | {tc['GeneCLR-DF']['strict_FDR0.1']} | {tc['GeneCLR-DF']['standard_FDR1']} | "
        f"{tc['GeneCLR-DF']['sensitive_F1']} | FDR0.1% / FDR1% / F1 |",
        f"| DefensePredictor | {tc['DefensePredictor']['strict']} | {tc['DefensePredictor']['standard']} | "
        f"{tc['DefensePredictor']['sensitive']} | log-odds cutoffs |",
    ])

    ov = summary["standard_level_overlaps"]
    lines.extend([
        "",
        "## Standard-Level Tool Overlaps",
        "| Category | Gene Count |",
        "|---|---:|",
        f"| DefenseFinder only | {ov['DefenseFinder_only']} |",
        f"| GeneCLR-DF only | {ov['GeneCLR-DF_only']} |",
        f"| DefensePredictor only | {ov['DefensePredictor_only']} |",
        f"| DefenseFinder + GeneCLR-DF (exclusive) | {ov['DefenseFinder_and_GeneCLR-DF_only']} |",
        f"| DefenseFinder + DefensePredictor (exclusive) | {ov['DefenseFinder_and_DefensePredictor_only']} |",
        f"| GeneCLR-DF + DefensePredictor (exclusive) | {ov['GeneCLR-DF_and_DefensePredictor_only']} |",
        f"| All three tools | {ov['all_three']} |",
        f"| Any tool at standard level | {ov['any_standard']} |",
    ])

    lines.extend(["", "## Top 20 Novel Loci (by Tier then Max Score)"])
    novel = systems_df[systems_df["source"] == "Integrated_Novel"].copy() if not systems_df.empty else pd.DataFrame()
    if novel.empty:
        lines.append("No novel candidate loci detected.")
    else:
        novel["_tier_rank"] = novel["tier"].map(TIER_RANK)
        novel["_max_score"] = novel.apply(_novel_sort_score, axis=1)
        novel = novel.sort_values(
            by=["_tier_rank", "_max_score", "n_genes", "system_id"],
            ascending=[True, False, False, True],
            kind="mergesort",
        ).head(20)
        lines.extend([
            "| System ID | Tier | Contig | Start | End | Genes | Supporting Tools | Max GeneCLR | Max DP | HMM Hits |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---|",
        ])
        for _, r in novel.iterrows():
            lines.append(
                f"| {r['system_id']} | {r['tier']} | {r['contig']} | {r['start']} | {r['end']} | "
                f"{r['n_genes']} | {r['supporting_tools']} | {_fmt_num(r['max_geneclr_logit'])} | "
                f"{_fmt_num(r['max_dp_log_odds'])} | {r['gene_names'] or '-'} |"
            )

    lines.extend(["", "## DefenseFinder Known Systems"])
    df_only = systems_df[systems_df["source"] == "DefenseFinder"].copy() if not systems_df.empty else pd.DataFrame()
    if df_only.empty:
        lines.append("No DefenseFinder systems detected.")
    else:
        lines.extend([
            "| System ID | Type | Subtype | Contig | Start | End | Genes | Supporting Tools | Adjacent Novel (n) |",
            "|---|---|---|---|---:|---:|---:|---|---:|",
        ])
        for _, r in df_only.iterrows():
            adj = f"{r['n_adjacent_novel']} ({r['adjacent_novel_genes']})" if r["n_adjacent_novel"] else "0"
            lines.append(
                f"| {r['system_id']} | {r['type']} | {r['subtype']} | {r['contig']} | "
                f"{r['start']} | {r['end']} | {r['n_genes']} | {r['supporting_tools']} | {adj} |"
            )

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_launcher_script(workdir: Path, cfg: dict) -> Path:
    """Write an executable one-click `<workdir>/view.sh` launcher for the track browser."""
    import shlex
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    python_bin = str(cfg.get("python_main") or sys.executable)
    script_path = workdir / "view.sh"
    script = (
        "#!/usr/bin/env bash\n"
        "# One-click DefenseHub Genome Track Browser launcher.\n"
        "# Usage: ./view.sh [PORT] [extra defensehub serve args...]\n"
        "set -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        f"PYTHON={shlex.quote(python_bin)}\n"
        f"REPO_ROOT={shlex.quote(str(repo_root))}\n"
        'if [[ "${1:-}" =~ ^[0-9]+$ ]]; then\n'
        '  PORT="$1"\n'
        "  shift\n"
        '  exec env PYTHONPATH="$REPO_ROOT" "$PYTHON" -m defensehub serve "$SCRIPT_DIR" --port "$PORT" "$@"\n'
        "else\n"
        '  exec env PYTHONPATH="$REPO_ROOT" "$PYTHON" -m defensehub serve "$SCRIPT_DIR" --port 8765 --auto-port "$@"\n'
        "fi\n"
    )
    script_path.write_text(script, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def run_integrate(workdir: Path, cfg: dict, sample: str | None = None) -> dict:
    """Integrate ORF table with DefenseFinder, GeneCLR-DF, and DefensePredictor outputs."""
    workdir = Path(workdir)
    cfg = cfg or {}
    sample_name = sample if sample else workdir.name

    orfs = _load_orfs(workdir)
    df_genes, df_systems, df_hmmer = _load_defensefinder(workdir)
    geneclr_df, geneclr_missing = _load_geneclr(workdir)
    dp_df, dp_missing = _load_defensepredictor(workdir)
    prostt5_df, prostt5_missing = _load_prostt5(workdir)
    contig_seqs, seq_lengths = _load_genome_fasta_from_gff(workdir)

    genes_df = _build_gene_table(orfs, df_genes, df_systems, df_hmmer, geneclr_df, dp_df, cfg, prostt5_df=prostt5_df)
    genes_df, systems_df = _build_systems_table(genes_df, df_systems, df_genes, cfg)
    genes_df = _annotate_island_dark_matter(genes_df)

    out_dir = workdir / "integrated"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master gene-level table (without sequence column).
    genes_df[GENE_TABLE_COLUMNS].to_csv(
        out_dir / "all_genes_integrated.tsv", sep="\t", index=False
    )

    # 2. Loci / systems table.
    systems_df[SYSTEM_TABLE_COLUMNS].to_csv(
        out_dir / "defense_systems_integrated.tsv", sep="\t", index=False
    )

    # 3. Candidate-only gene table (with sequence and locus_id).
    cand_df = genes_df[genes_df["tier"] != "Not_Candidate"].reset_index(drop=True)
    cand_df[CANDIDATE_TABLE_COLUMNS].to_csv(
        out_dir / "defense_genes_all_candidates.tsv", sep="\t", index=False
    )

    # 3b. Defense-island dark-matter table (guilt-by-association non-candidates embedded in/flanking islands).
    idm_df = genes_df[genes_df["island_dark_matter"]].reset_index(drop=True)
    idm_df[CANDIDATE_TABLE_COLUMNS].to_csv(
        out_dir / "island_dark_matter.tsv", sep="\t", index=False
    )

    # 4. Candidate protein FASTA.
    _write_candidate_proteins_faa(cand_df, out_dir / "defense_proteins.faa")

    # 5. Locus nucleotide FASTA (only when embedded ##FASTA is present in prep/genome.gff).
    if contig_seqs:
        _write_loci_fna(systems_df, contig_seqs, out_dir / "defense_loci.fna")

    # 6. GFF3 annotation track.
    _write_gff3(systems_df, cand_df, seq_lengths, out_dir / "defense_systems.gff3")

    # 7. JSON summary, Markdown report, interactive Track Browser HTML & one-click launcher.
    summary = _build_summary(genes_df, systems_df, cfg, sample_name, geneclr_missing, dp_missing)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_report_md(summary, systems_df, out_dir / "report.md")
    from .browser import write_genome_browser_html
    browser_genes_df = genes_df
    ann_path = workdir / "structure" / "structure_annotations.tsv"
    if ann_path.is_file() and ann_path.stat().st_size > 0:
        try:
            ann_df = pd.read_csv(ann_path, sep="\t", dtype={"gene_id": str})
            s_cols = [
                c for c in (
                    "msa_depth", "fold_plddt", "fold_ptm", "fold_status",
                    "fs_activity", "fs_defense_system", "fs_defense_subsystem", "fs_defense_gene",
                    "fs_tmscore", "fs_evalue", "fs_fident", "struct_class",
                )
                if c in ann_df.columns
            ]
            if s_cols:
                browser_genes_df = genes_df.merge(
                    ann_df[["gene_id"] + s_cols].drop_duplicates(subset=["gene_id"]),
                    on="gene_id",
                    how="left",
                )
        except Exception:
            pass
    write_genome_browser_html(browser_genes_df, systems_df, summary, seq_lengths, out_dir / "defense_browser.html")
    _write_launcher_script(workdir, cfg)

    # 8. Completion marker written LAST.
    (out_dir / "integrate.done").write_text("ok\n", encoding="utf-8")
    return summary
