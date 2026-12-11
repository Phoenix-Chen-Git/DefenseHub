"""Generate a minimalist pure-white, 60fps offline interactive Genome Track Browser HTML.

Tracks (synchronized on genomic coordinates):
1. INTEGRATED   — Integrated DefenseHub systems & novel candidate loci (Tier 1-4)
2. ORFs         — All genome ORFs (+ / - directional gene arrows)
3. DefenseFinder— Dedicated DF track (Known DF Systems + raw HMM hit bit-scores)
4. GeneCLR      — GeneCLR-DF logit_Def score track + FDR 0.1% / 1% / F1 cutoffs
5. DefPred      — DefensePredictor mean_log_odds track + Strict / Std / Sens cutoffs
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _clean_float(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return round(f, 4) if np.isfinite(f) else None


def _build_payload(
    genes_df: pd.DataFrame,
    systems_df: pd.DataFrame,
    summary: dict,
    seq_lengths: dict[str, int],
) -> dict:
    """Pack compact per-contig ORF, system, and threshold data for the HTML viewer."""
    contigs_order = list(dict.fromkeys(genes_df["contig"].astype(str).tolist()))
    contig_lengths: dict[str, int] = {}
    for c in contigs_order:
        sub = genes_df[genes_df["contig"] == c]
        max_end = int(sub["end"].max()) if not sub.empty else 1
        contig_lengths[c] = max(int(seq_lengths.get(c, 0)), max_end, 1)

    tier_to_idx = {
        "Not_Candidate": 0,
        "Tier1_Known_System": 1,
        "Tier2_HighConf_Novel": 2,
        "Tier3_MediumConf_Novel": 3,
        "Tier4_Sensitive_Candidate": 4,
    }

    # Compact per-ORF tuple:
    # 0:gene_id, 1:idx, 2:start, 3:end, 4:strand(1/-1), 5:tier_idx,
    # 6:gclr, 7:dp, 8:df_name, 9:hmm_name, 10:tools, 11:locus_id,
    # 12:aa_len, 13:product, 14:hmm_score, 15:in_df_sys(0/1), 16:hmm_ieval,
    # 17:fold_plddt, 18:fs_defense_system, 19:fs_defense_gene, 20:fs_tmscore, 21:struct_class,
    # 22:p5_defense_system, 23:p5_defense_gene, 24:p5_evalue_str, 25:p5_score_norm, 26:p5_activity,
    # 27:is_idm(0/1), 28:island_context
    orfs_by_contig: dict[str, list] = {c: [] for c in contigs_order}
    idm_rows_by_contig: dict[str, list[dict]] = {}
    for row in genes_df.itertuples(index=False):
        c = str(row.contig)
        ieval = getattr(row, "df_hmm_best_ieval", None)
        ieval_str = f"{float(ieval):.2e}" if (ieval is not None and pd.notna(ieval) and np.isfinite(float(ieval))) else ""
        fs_sys = getattr(row, "fs_defense_system", "")
        fs_gene = getattr(row, "fs_defense_gene", "")
        sclass = getattr(row, "struct_class", "")
        t_idx = tier_to_idx.get(str(row.tier), 0)
        is_idm = 1 if (t_idx == 0 and bool(getattr(row, "island_dark_matter", False))) else 0
        idm_ctx = str(getattr(row, "island_context", "")) if (is_idm and pd.notna(getattr(row, "island_context", ""))) else ""
        p5_sys = getattr(row, "p5_defense_system", "")
        p5_gene = getattr(row, "p5_defense_gene", "")
        p5_act = getattr(row, "p5_activity", "")
        p5_ev = getattr(row, "p5_evalue", None)
        p5_qcov = getattr(row, "p5_qcov", None)
        p5_ev_str = ""
        p5_norm = None
        if (t_idx > 0 or is_idm) and p5_ev is not None and pd.notna(p5_ev) and np.isfinite(float(p5_ev)):
            ev_f = float(p5_ev)
            qcov_f = float(p5_qcov) if (p5_qcov is not None and pd.notna(p5_qcov)) else 1.0
            ev_lim = 1e-3 if is_idm else 1e-5
            if ev_f <= ev_lim and qcov_f >= 0.5 and str(p5_sys):
                p5_ev_str = f"{ev_f:.2e}"
                neglog = 35.0 if ev_f <= 0 else -float(np.log10(ev_f))
                p5_norm = round(min(0.95, max(0.35, neglog / 35.0)), 3)
        if is_idm:
            idm_rows_by_contig.setdefault(c, []).append({
                "gene_id": str(row.gene_id),
                "idx": int(row.idx),
                "start": int(row.start),
                "end": int(row.end),
                "gclr": _clean_float(row.geneclr_logit),
                "dp": _clean_float(row.dp_mean_log_odds),
                "ctx": idm_ctx,
                "p5_sys": str(p5_sys) if (p5_norm is not None and pd.notna(p5_sys)) else "",
                "p5_ev": p5_ev_str,
            })
        orfs_by_contig.setdefault(c, []).append([
            str(row.gene_id),
            int(row.idx),
            int(row.start),
            int(row.end),
            1 if str(row.strand) == "+" else -1,
            t_idx,
            _clean_float(row.geneclr_logit),
            _clean_float(row.dp_mean_log_odds),
            str(row.df_gene_name) if pd.notna(row.df_gene_name) else "",
            str(row.df_hmm_best_name) if pd.notna(row.df_hmm_best_name) else "",
            str(row.tools_supporting) if pd.notna(row.tools_supporting) else "",
            str(row.locus_id) if pd.notna(row.locus_id) else "",
            int(row.aa_len),
            "",
            _clean_float(getattr(row, "df_hmm_best_score", None)),
            1 if bool(getattr(row, "in_df_system", False)) else 0,
            ieval_str,
            _clean_float(getattr(row, "fold_plddt", None)),
            str(fs_sys) if pd.notna(fs_sys) else "",
            str(fs_gene) if pd.notna(fs_gene) else "",
            _clean_float(getattr(row, "fs_tmscore", None)),
            str(sclass) if pd.notna(sclass) else "",
            str(p5_sys) if (p5_norm is not None and pd.notna(p5_sys)) else "",
            str(p5_gene) if (p5_norm is not None and pd.notna(p5_gene)) else "",
            p5_ev_str,
            p5_norm,
            str(p5_act) if (p5_norm is not None and pd.notna(p5_act)) else "",
            is_idm,
            idm_ctx,
        ])

    systems_list = []
    if not systems_df.empty:
        for row in systems_df.itertuples(index=False):
            systems_list.append({
                "id": str(row.system_id),
                "source": str(row.source),
                "tier": str(row.tier),
                "tier_idx": tier_to_idx.get(str(row.tier), 0),
                "type": str(row.type) if pd.notna(row.type) else "",
                "subtype": str(row.subtype) if pd.notna(row.subtype) else "",
                "contig": str(row.contig),
                "start": int(row.start),
                "end": int(row.end),
                "n_genes": int(row.n_genes),
                "gene_ids": str(row.gene_ids) if pd.notna(row.gene_ids) else "",
                "gene_names": str(row.gene_names) if pd.notna(row.gene_names) else "",
                "tools": str(row.supporting_tools) if pd.notna(row.supporting_tools) else "",
                "max_gclr": _clean_float(row.max_geneclr_logit),
                "max_dp": _clean_float(row.max_dp_log_odds),
                "adj_n": int(row.n_adjacent_novel) if pd.notna(row.n_adjacent_novel) else 0,
                "adj_genes": str(row.adjacent_novel_genes) if pd.notna(row.adjacent_novel_genes) else "",
                "mean_plddt": _clean_float(getattr(row, "mean_plddt", None)),
                "fs_top": str(getattr(row, "fs_top_defense_system", "")) if pd.notna(getattr(row, "fs_top_defense_system", "")) else "",
                "fs_max_tm": _clean_float(getattr(row, "fs_max_tmscore", None)),
                "struct_classes": str(getattr(row, "struct_classes", "")) if pd.notna(getattr(row, "struct_classes", "")) else "",
            })

    # Group contiguous Island_DarkMatter ORFs into compact IDM loci for track & table display
    for c, idm_rows in idm_rows_by_contig.items():
        idm_rows.sort(key=lambda r: r["idx"])
        clusters: list[list[dict]] = [[idm_rows[0]]]
        for r in idm_rows[1:]:
            if r["idx"] - clusters[-1][-1]["idx"] <= 1:
                clusters[-1].append(r)
            else:
                clusters.append([r])
        for cl in clusters:
            first_i, last_i = cl[0]["idx"], cl[-1]["idx"]
            lid = f"IDM_{c}_{first_i}" if first_i == last_i else f"IDM_{c}_{first_i}-{last_i}"
            gclrs = [x["gclr"] for x in cl if x["gclr"] is not None]
            dps = [x["dp"] for x in cl if x["dp"] is not None]
            p5_hits = [f"{x['p5_sys']}({x['p5_ev']})" for x in cl if x["p5_sys"]]
            ctx_lbl = "; ".join(dict.fromkeys(x["ctx"] for x in cl if x["ctx"]))
            systems_list.append({
                "id": lid,
                "source": "Island_DarkMatter",
                "tier": "Island_DarkMatter",
                "tier_idx": 5,
                "type": "Island_DarkMatter",
                "subtype": ctx_lbl,
                "contig": c,
                "start": min(x["start"] for x in cl),
                "end": max(x["end"] for x in cl),
                "n_genes": len(cl),
                "gene_ids": ",".join(x["gene_id"] for x in cl),
                "gene_names": ";".join(dict.fromkeys(p5_hits)) if p5_hits else ctx_lbl,
                "tools": "Island_Context",
                "max_gclr": max(gclrs) if gclrs else None,
                "max_dp": max(dps) if dps else None,
                "adj_n": 0,
                "adj_genes": "",
                "mean_plddt": None,
                "fs_top": cl[0]["p5_sys"] if p5_hits else "",
                "fs_max_tm": None,
                "struct_classes": "Island_DarkMatter",
            })

    return {
        "mode": "defensehub",
        "sample": summary.get("sample", "sample"),
        "summary": summary,
        "contigs": contigs_order,
        "contig_lengths": contig_lengths,
        "orfs": orfs_by_contig,
        "systems": systems_list,
        "cutoffs": {
            "gclr_fdr01": 8.17708,
            "gclr_fdr1": -0.742188,
            "gclr_f1": -4.74219,
            "dp_strict": float(summary.get("thresholds", {}).get("dp_strict", 4.0)),
            "dp_standard": float(summary.get("thresholds", {}).get("dp_standard", 2.0)),
            "dp_sensitive": float(summary.get("thresholds", {}).get("dp_sensitive", 0.0)),
        },
    }


def _empty_payload() -> dict:
    return {
        "mode": "standalone",
        "sample": "Load GFF3 / FASTA",
        "summary": {"total_orfs": 0, "tier_counts": {}, "n_df_systems": 0},
        "contigs": [],
        "contig_lengths": {},
        "orfs": {},
        "systems": [],
        "cutoffs": {
            "gclr_fdr01": 8.17708,
            "gclr_fdr1": -0.742188,
            "gclr_f1": -4.74219,
            "dp_strict": 4.0,
            "dp_standard": 2.0,
            "dp_sensitive": 0.0,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DefenseHub — __SAMPLE__</title>
<style>
  :root {
    --border: #e5e7eb; --border-strong: #d1d5db;
    --text: #111827; --muted: #6b7280;
    --t1: #1d4ed8; --t2: #dc2626; --t3: #d97706; --t4: #7c3aed;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; background: #ffffff; color: var(--text); font-size: 12.5px; }
  header { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 12px; padding: 9px 18px; background: #ffffff; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 14.5px; font-weight: 600; color: #111827; }
  header h1 span { font-weight: 400; color: #4b5563; }
  .stats { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }
  .pill { font-size: 12px; font-weight: 500; color: #374151; }
  .pill.t1 { color: var(--t1); }
  .pill.t2 { color: var(--t2); }
  .pill.t3 { color: var(--t3); }
  .pill.t4 { color: var(--t4); }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 7px 18px; background: #ffffff; border-bottom: 1px solid var(--border); }
  .toolbar select, .toolbar input, .toolbar button {
    background: #ffffff; color: #111827; border: 1px solid var(--border-strong);
    border-radius: 4px; padding: 4px 9px; font-size: 12px;
  }
  .toolbar button { cursor: pointer; font-weight: 500; }
  .toolbar button:hover { background: #f3f4f6; border-color: #9ca3af; }
  .toolbar button.primary { background: #111827; border-color: #111827; color: #ffffff; }
  .toolbar button.primary:hover { background: #374151; }
  .toolbar .coord-label { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #111827; margin-left: auto; font-size: 12px; }
  .browser-wrap { position: relative; padding: 8px 18px 4px 18px; background: #ffffff; }
  #overviewCanvas, #trackCanvas {
    display: block; width: 100%; background: #ffffff; border: 1px solid var(--border); border-radius: 4px;
    touch-action: none; user-select: none;
  }
  #overviewCanvas { height: 42px; cursor: pointer; margin-bottom: 6px; }
  #trackCanvas { height: 610px; cursor: grab; }
  #trackCanvas.dragging { cursor: grabbing; }
  #emptyOverlay {
    display: none; position: absolute; inset: 8px 18px 4px 18px;
    background: rgba(255, 255, 255, 0.96); border: 1px dashed #9ca3af; border-radius: 4px;
    align-items: center; justify-content: center; flex-direction: column; gap: 10px;
    text-align: center; z-index: 20; padding: 24px;
  }
  #emptyOverlay h2 { margin: 0; font-size: 16px; font-weight: 600; color: #111827; }
  #emptyOverlay p { margin: 0; color: #6b7280; max-width: 520px; line-height: 1.5; }
  #dropOverlay {
    display: none; position: fixed; inset: 0; z-index: 1000;
    background: rgba(255, 255, 255, 0.92); border: 3px dashed #111827;
    align-items: center; justify-content: center; flex-direction: column; gap: 6px;
    font-size: 18px; font-weight: 600; color: #111827; pointer-events: none;
  }
  #serverModal {
    display: none; position: fixed; inset: 0; z-index: 1100;
    background: rgba(17, 24, 39, 0.35); align-items: center; justify-content: center;
  }
  .modal-card {
    width: min(740px, 92vw); max-height: 80vh; display: flex; flex-direction: column;
    background: #ffffff; border: 1px solid var(--border-strong); border-radius: 6px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.12); overflow: hidden;
  }
  .modal-head {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 14px; background: #ffffff; border-bottom: 1px solid var(--border); font-weight: 600; color: #111827;
  }
  .modal-bar { display: flex; gap: 6px; padding: 8px 14px; border-bottom: 1px solid var(--border); background: #ffffff; }
  .modal-bar input {
    flex: 1; background: #ffffff; color: #111827; border: 1px solid var(--border-strong);
    border-radius: 4px; padding: 5px 8px; font-family: ui-monospace, monospace; font-size: 12px;
  }
  .modal-bar button, .modal-head button {
    background: #ffffff; color: #111827; border: 1px solid var(--border-strong); border-radius: 4px;
    padding: 4px 10px; cursor: pointer; font-weight: 500; font-size: 12px;
  }
  .modal-bar button:hover, .modal-head button:hover { background: #f3f4f6; }
  .modal-list { overflow: auto; flex: 1; }
  .srv-row {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    padding: 6px 14px; cursor: pointer; border-bottom: 1px solid #f3f4f6;
    font-family: ui-monospace, monospace; font-size: 12px; color: #111827;
  }
  .srv-row:hover { background: #f9fafb; }
  .srv-dir { color: #1d4ed8; font-weight: 600; }
  .srv-gff { color: #b45309; }
  .srv-fa { color: #047857; }
  .srv-size { color: #9ca3af; font-size: 11px; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; padding: 5px 18px; color: var(--muted); font-size: 11.5px; align-items: center; background: #ffffff; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
  .hint { margin-left: auto; color: #9ca3af; }
  #tooltip {
    position: fixed; pointer-events: none; z-index: 999; display: none;
    max-width: 400px; background: #ffffff; color: #111827; border: 1px solid #d1d5db;
    border-radius: 5px; padding: 8px 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.10);
    font-size: 11.5px; line-height: 1.45;
  }
  #tooltip .tt-title { font-weight: 600; color: #111827; margin-bottom: 4px; border-bottom: 1px solid #f3f4f6; padding-bottom: 3px; font-family: ui-monospace, monospace; }
  #tooltip .tt-kv { display: flex; justify-content: space-between; gap: 12px; }
  #tooltip .tt-k { color: #6b7280; flex-shrink: 0; }
  #tooltip .tt-v { font-family: ui-monospace, monospace; text-align: right; word-break: break-all; color: #111827; }
  .table-section { padding: 8px 18px 24px 18px; background: #ffffff; }
  .table-controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; align-items: center; }
  .table-controls input, .table-controls select {
    background: #ffffff; color: #111827; border: 1px solid var(--border-strong);
    border-radius: 4px; padding: 4px 8px; font-size: 12px;
  }
  .table-box { max-height: 340px; overflow: auto; border: 1px solid var(--border); border-radius: 4px; background: #ffffff; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { position: sticky; top: 0; background: #f9fafb; color: #374151; font-weight: 600; text-align: left; padding: 6px 9px; border-bottom: 1px solid var(--border-strong); cursor: pointer; user-select: none; white-space: nowrap; }
  td { padding: 5px 9px; border-bottom: 1px solid #f3f4f6; white-space: nowrap; color: #111827; }
  tr.sys-row { cursor: pointer; }
  tr.sys-row:hover { background: #f9fafb; }
  tr.sys-row.active { background: #eff6ff; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 11px; font-weight: 600; border: 1px solid transparent; }
  .b-0 { background: #f3f4f6; color: #4b5563; }
  .b-1 { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
  .b-2 { background: #fef2f2; color: #dc2626; border-color: #fecaca; }
  .b-3 { background: #fffbeb; color: #b45309; border-color: #fde68a; }
  .b-4 { background: #f5f3ff; color: #6d28d9; border-color: #ddd6fe; }
  .b-fs { background: #f0fdfa; color: #0f766e; border-color: #99f6e4; }
  .b-idm { background: #eef2ff; color: #4338ca; border-color: #c7d2fe; border-style: dashed; }
  .pill.fs { background: #f0fdfa; color: #0f766e; border-color: #99f6e4; }
  .pill.idm { color: #4338ca; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<header>
  <h1>DefenseHub — <span id="sampleTitle"></span></h1>
  <div class="stats" id="statsPills"></div>
</header>

<div class="toolbar">
  <button id="btnServerBrowse" class="primary" style="display:none">Server Files</button>
  <button id="btnOpenFiles" class="primary">Open GFF3 / FASTA</button>
  <input id="fileInput" type="file" multiple accept=".gff,.gff3,.gtf,.fna,.fa,.fasta,.fas,.txt" style="display:none" />
  <select id="contigSelect"></select>
  <button id="btnZoomIn" title="Zoom in">+</button>
  <button id="btnZoomOut" title="Zoom out">&minus;</button>
  <button id="btnPanLeft" title="Pan left">&larr;</button>
  <button id="btnPanRight" title="Pan right">&rarr;</button>
  <button id="btnReset">Reset</button>
  <input id="regionInput" type="text" placeholder="start-end" size="18" />
  <button id="btnJump">Go</button>
  <span class="coord-label" id="coordLabel"></span>
</div>

<div class="browser-wrap">
  <canvas id="overviewCanvas"></canvas>
  <canvas id="trackCanvas"></canvas>
  <div id="emptyOverlay">
    <h2>Drop GFF3 / FASTA files here</h2>
    <p>Supports any <b>.gff / .gff3</b> (including embedded <code>##FASTA</code>) and <b>.fna / .fa / .fasta</b>.</p>
    <button id="btnOpenOverlay" class="primary" style="padding:7px 16px;font-size:12.5px;border-radius:4px;cursor:pointer;border:1px solid #111827;background:#111827;color:#fff;font-weight:500;">Choose GFF3 / FASTA Files...</button>
  </div>
</div>

<div class="legend">
  <span><i class="swatch" style="background:#1d4ed8"></i>Tier 1 / DF System</span>
  <span><i class="swatch" style="background:#dc2626"></i>Tier 2 HighConf</span>
  <span><i class="swatch" style="background:#d97706"></i>Tier 3 MedConf</span>
  <span><i class="swatch" style="background:#7c3aed"></i>Tier 4 Sensitive</span>
  <span><i class="swatch" style="background:#0284c7"></i>DF HMM Hit</span>
  <span><i class="swatch" style="background:#0f766e"></i>Foldseek Known</span>
  <span><i class="swatch" style="background:#0891b2"></i>Foldseek Remote</span>
  <span><span style="color:#0d9488;font-weight:700;margin-right:3px">&#9660;</span>Foldseek-only (3 tools missed)</span>
  <span><i class="swatch" style="background:#9333ea"></i>Antidefense [ADF]</span>
  <span><i class="swatch" style="background:#ffffff;border:1.5px solid #e11d48"></i>Putative Novel Fold</span>
  <span><i class="swatch" style="background:#eef2ff;border:1.5px dashed #4f46e5"></i>&#9671; Island Dark Matter</span>
  <span><i class="swatch" style="background:#d1d5db"></i>Background ORF</span>
  <span class="hint">Drag = Pan &middot; Wheel = Zoom &middot; Shift+Wheel / Trackpad = Scroll &middot; Click row = Jump</span>
</div>

<div class="table-section">
  <div class="table-controls">
    <strong id="tableTitle">Systems &amp; Loci (<span id="rowCount">0</span>)</strong>
    <select id="tierFilter">
      <option value="ALL">All Tiers</option>
      <option value="1">Tier 1: DF Known</option>
      <option value="2">Tier 2: HighConf Novel</option>
      <option value="3">Tier 3: MedConf Novel</option>
      <option value="4">Tier 4: Sensitive</option>
      <option value="FS_ONLY">Foldseek-only (3 tools missed)</option>
      <option value="IDM">&#9671; Island Dark Matter (guilt-by-association)</option>
      <option value="12">Tier 1 + Tier 2</option>
    </select>
    <input id="searchBox" type="text" placeholder="Filter ID, type, HMM, gene, tool..." size="30" />
  </div>
  <div class="table-box">
    <table>
      <thead>
        <tr>
          <th data-sort="id">ID</th>
          <th data-sort="tier_idx">Tier</th>
          <th data-sort="type">Type / Subtype</th>
          <th data-sort="contig">Contig</th>
          <th data-sort="start">Start</th>
          <th data-sort="end">End</th>
          <th data-sort="n_genes">Genes</th>
          <th data-sort="tools">Tools / Strand</th>
          <th data-sort="max_gclr">Max GeneCLR</th>
          <th data-sort="max_dp">Max DP</th>
          <th data-sort="fs_max_tm">Foldseek (TM)</th>
          <th data-sort="gene_names">Profiles / Product</th>
        </tr>
      </thead>
      <tbody id="sysBody"></tbody>
    </table>
  </div>
</div>

<div id="tooltip"></div>
<div id="dropOverlay">
  <div>Drop .gff3 / .fna / .fasta files</div>
</div>

<div id="serverModal">
  <div class="modal-card">
    <div class="modal-head">
      <span>Server Files (GFF3 / FASTA)</span>
      <button id="btnCloseModal">Close</button>
    </div>
    <div class="modal-bar">
      <input id="srvDirInput" type="text" placeholder="/path/to/genomes/..." />
      <button id="btnSrvGo">Open</button>
    </div>
    <div class="modal-list" id="srvFileList"></div>
  </div>
</div>

<script>
let DATA = __PAYLOAD_JSON__;

const TIER_COLORS = {
  0: "#d1d5db",
  1: "#1d4ed8",
  2: "#dc2626",
  3: "#d97706",
  4: "#7c3aed",
};
const TIER_NAMES = {
  0: "ORF / Feature",
  1: "Tier1_Known_System",
  2: "Tier2_HighConf_Novel",
  3: "Tier3_MediumConf_Novel",
  4: "Tier4_Sensitive_Candidate",
};
const TIER_STR_TO_IDX = {
  "Not_Candidate": 0,
  "Tier1_Known_System": 1,
  "Tier2_HighConf_Novel": 2,
  "Tier3_MediumConf_Novel": 3,
  "Tier4_Sensitive_Candidate": 4,
};
const BASE_COLORS = { A: "#16a34a", T: "#dc2626", G: "#d97706", C: "#2563eb", N: "#9ca3af" };

const OV_H = 42;
const TR_H = 610;
const PAD_L = 94;
const PAD_R = 14;

const state = {
  contig: "",
  viewStart: 1,
  viewEnd: 100000,
  selectedSystemId: null,
  sortKey: "tier_idx",
  sortAsc: true,
  hitBoxes: [],
  dragging: false,
  dragX: 0,
  dragStart: 1,
  dragEnd: 100000,
  fastaSeqs: {},
  hasDfTrack: false,
  hasGclr: false,
  hasDp: false,
  hasFoldseek: false,
  serverMode: false,
  serverCwd: "",
  // Performance caches (no per-frame canvas reallocation!)
  ovW: 1000,
  trW: 1000,
  ovCtx: null,
  trCtx: null,
  ovBgCanvas: document.createElement("canvas"),
  ovBgContig: null,
  rafId: 0,
  systemsByContig: {},
  dfSystemsByContig: {},
};

const ovCanvas = document.getElementById("overviewCanvas");
const trCanvas = document.getElementById("trackCanvas");
const tooltip = document.getElementById("tooltip");
const coordLabel = document.getElementById("coordLabel");

function fmtBp(n) { return Math.round(n).toLocaleString("en-US"); }
function fmtSpan(bp) {
  if (bp >= 1e6) return (bp / 1e6).toFixed(2) + " Mb";
  if (bp >= 1e3) return (bp / 1e3).toFixed(1) + " kb";
  return Math.round(bp) + " bp";
}
function fmtNum(v, d = 2) {
  return (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d);
}
function decodeAttr(v) {
  try { return decodeURIComponent(v); } catch { return v; }
}

// Binary search: first index where end >= target (assumes sorted by start; small backstep handles overlaps)
function sliceVisibleOrfs(arr, vStart, vEnd) {
  const n = arr.length;
  if (!n) return [];
  let lo = 0, hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid][2] < vStart) lo = mid + 1;
    else hi = mid;
  }
  let startIdx = Math.max(0, lo - 4);
  const out = [];
  for (let i = startIdx; i < n; i++) {
    const g = arr[i];
    if (g[2] > vEnd) break;
    if (g[3] >= vStart) out.push(g);
  }
  return out;
}

function indexData() {
  state.hasGclr = false;
  state.hasDp = false;
  state.hasDfTrack = false;
  state.hasFoldseek = false;
  state.systemsByContig = {};
  state.dfSystemsByContig = {};
  for (const c of DATA.contigs) {
    state.systemsByContig[c] = [];
    state.dfSystemsByContig[c] = [];
    const arr = DATA.orfs[c] || [];
    for (let i = 0; i < arr.length; i++) {
      const g = arr[i];
      if (g[6] !== null && g[6] !== undefined) state.hasGclr = true;
      if (g[7] !== null && g[7] !== undefined) state.hasDp = true;
      if (g[8] || g[9] || g[15]) state.hasDfTrack = true;
      if (g[21] || (g[17] !== null && g[17] !== undefined) || (g[25] !== null && g[25] !== undefined)) state.hasFoldseek = true;
    }
  }
  if (DATA.mode !== "gff3_generic") {
    for (const s of DATA.systems) {
      if (!state.systemsByContig[s.contig]) state.systemsByContig[s.contig] = [];
      state.systemsByContig[s.contig].push(s);
      if (s.source === "DefenseFinder" || s.tier_idx === 1) {
        if (!state.dfSystemsByContig[s.contig]) state.dfSystemsByContig[s.contig] = [];
        state.dfSystemsByContig[s.contig].push(s);
        state.hasDfTrack = true;
      }
    }
    for (const c of Object.keys(state.systemsByContig)) {
      state.systemsByContig[c].sort((a, b) => a.start - b.start);
      (state.dfSystemsByContig[c] || []).sort((a, b) => a.start - b.start);
    }
  }
  state.ovBgContig = null;
}

function initCanvases() {
  const dpr = window.devicePixelRatio || 1;
  state.ovW = ovCanvas.clientWidth || 1000;
  state.trW = trCanvas.clientWidth || 1000;
  ovCanvas.width = Math.round(state.ovW * dpr);
  ovCanvas.height = Math.round(OV_H * dpr);
  trCanvas.width = Math.round(state.trW * dpr);
  trCanvas.height = Math.round(TR_H * dpr);
  state.ovCtx = ovCanvas.getContext("2d");
  state.trCtx = trCanvas.getContext("2d");
  state.ovCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  state.trCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  state.ovBgContig = null;
}

function rebuildOverviewCache() {
  const dpr = window.devicePixelRatio || 1;
  const w = state.ovW, h = OV_H;
  const bg = state.ovBgCanvas;
  bg.width = Math.round(w * dpr);
  bg.height = Math.round(h * dpr);
  const ctx = bg.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);
  if (!state.contig) return;

  const maxLen = DATA.contig_lengths[state.contig] || 1;
  const plotW = w - PAD_L - PAD_R;
  const xOf = bp => PAD_L + ((bp - 1) / maxLen) * plotW;

  ctx.fillStyle = "#374151";
  ctx.font = "600 10px sans-serif";
  ctx.fillText("OVERVIEW", 8, 17);
  ctx.fillStyle = "#9ca3af";
  ctx.font = "9.5px monospace";
  ctx.fillText(fmtSpan(maxLen), 8, 31);

  ctx.strokeStyle = "#e5e7eb";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(PAD_L, 21);
  ctx.lineTo(w - PAD_R, 21);
  ctx.stroke();

  if (DATA.mode !== "gff3_generic") {
    const sysList = state.systemsByContig[state.contig] || [];
    const fsOnlyList = [];
    const idmList = [];
    for (const s of sysList) {
      if (isIslandDarkMatter(s)) {
        idmList.push(s);
        continue;
      }
      if (isFoldseekOnly(s)) {
        fsOnlyList.push(s);
        continue;
      }
      const x1 = xOf(s.start);
      const x2 = Math.max(x1 + 2, xOf(s.end));
      ctx.fillStyle = TIER_COLORS[s.tier_idx] || "#9ca3af";
      const y = s.tier_idx === 1 ? 8 : (s.tier_idx === 2 ? 12 : 16);
      const bh = s.tier_idx === 1 ? 26 : (s.tier_idx === 2 ? 18 : 11);
      ctx.fillRect(x1, y, x2 - x1, bh);
    }
    // Draw Island Dark Matter loci as subtle bottom indigo markers
    for (const s of idmList) {
      const x1 = xOf(s.start);
      const x2 = Math.max(x1 + 2, xOf(s.end));
      ctx.fillStyle = "#6366f1";
      ctx.globalAlpha = 0.72;
      ctx.fillRect(x1, 29, x2 - x1, 8);
    }
    ctx.globalAlpha = 1;
    // Draw Foldseek-only rescues (missed by DF, GeneCLR, DefPred) ON TOP with crisp teal bars + top ▼ pointers
    for (const s of fsOnlyList) {
      const x1 = xOf(s.start);
      const x2 = Math.max(x1 + 2.5, xOf(s.end));
      const xm = (x1 + x2) * 0.5;
      ctx.fillStyle = "#0d9488";
      ctx.fillRect(x1, 10, x2 - x1, 24);
      ctx.beginPath();
      ctx.moveTo(xm, 9);
      ctx.lineTo(xm - 3.5, 3);
      ctx.lineTo(xm + 3.5, 3);
      ctx.closePath();
      ctx.fill();
    }
  } else {
    const orfs = DATA.orfs[state.contig] || [];
    ctx.fillStyle = "#2563eb";
    ctx.globalAlpha = 0.4;
    const step = Math.max(1, Math.floor(orfs.length / 1500));
    for (let i = 0; i < orfs.length; i += step) {
      const g = orfs[i];
      ctx.fillRect(xOf(g[2]), g[4] >= 0 ? 11 : 22, Math.max(1, xOf(g[3]) - xOf(g[2])), 8);
    }
    ctx.globalAlpha = 1;
  }
  state.ovBgContig = state.contig;
}

function renderOverview() {
  const ctx = state.ovCtx;
  if (!ctx) return;
  if (state.ovBgContig !== state.contig) rebuildOverviewCache();
  const w = state.ovW, h = OV_H;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(state.ovBgCanvas, 0, 0, w, h);
  if (!state.contig) return;

  const maxLen = DATA.contig_lengths[state.contig] || 1;
  const plotW = w - PAD_L - PAD_R;
  const xOf = bp => PAD_L + ((bp - 1) / maxLen) * plotW;
  const vx1 = xOf(state.viewStart);
  const vx2 = Math.max(vx1 + 4, xOf(state.viewEnd));
  ctx.fillStyle = "rgba(29, 78, 216, 0.10)";
  ctx.fillRect(vx1, 2, vx2 - vx1, h - 4);
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(vx1, 2, vx2 - vx1, h - 4);
}

function drawGeneArrow(ctx, x1, x2, yMid, halfH, strand, color) {
  const width = Math.max(1.5, x2 - x1);
  ctx.fillStyle = color;
  if (width < 5) {
    ctx.fillRect(x1, yMid - halfH, width, halfH * 2);
  } else {
    const head = Math.min(8, width * 0.42);
    ctx.beginPath();
    if (strand >= 0) {
      ctx.moveTo(x1, yMid - halfH);
      ctx.lineTo(x2 - head, yMid - halfH);
      ctx.lineTo(x2, yMid);
      ctx.lineTo(x2 - head, yMid + halfH);
      ctx.lineTo(x1, yMid + halfH);
    } else {
      ctx.moveTo(x2, yMid - halfH);
      ctx.lineTo(x1 + head, yMid - halfH);
      ctx.lineTo(x1, yMid);
      ctx.lineTo(x1 + head, yMid + halfH);
      ctx.lineTo(x2, yMid + halfH);
    }
    ctx.closePath();
    ctx.fill();
  }
}

function drawDefenseFinderTrack(ctx, visOrfs, dfSystems, track, xOf, xMin, xMax, span, buildHits) {
  // Upper band: Known DefenseFinder Systems
  const sysY = track.y + 18;
  const sysH = 16;
  for (let i = 0; i < dfSystems.length; i++) {
    const s = dfSystems[i];
    if (s.end < state.viewStart || s.start > state.viewEnd) continue;
    const x1 = Math.max(xMin, xOf(s.start));
    const x2 = Math.min(xMax, Math.max(x1 + 4, xOf(s.end)));
    ctx.fillStyle = "#1d4ed8";
    ctx.fillRect(x1, sysY, x2 - x1, sysH);
    const label = s.subtype && s.subtype !== s.type ? `${s.type} (${s.subtype})` : (s.type || s.id);
    ctx.fillStyle = "#111827";
    ctx.font = "600 9.5px sans-serif";
    ctx.fillText(label, x1 + 2, sysY - 3);
    if (buildHits) {
      state.hitBoxes.push({ kind: "system", x1, y1: sysY, x2: Math.max(x2, x1 + 10), y2: sysY + sysH, item: s });
    }
  }

  // Lower band: All raw HMMER hits (bit-score bars, including solo / partial HMM hits)
  const hmmTop = track.y + 42;
  const hmmBot = track.y + track.h - 10;
  const hmmH = Math.max(12, hmmBot - hmmTop);
  ctx.strokeStyle = "#e5e7eb";
  ctx.beginPath();
  ctx.moveTo(xMin, hmmBot);
  ctx.lineTo(xMax, hmmBot);
  ctx.stroke();

  let maxScore = 250;
  for (let i = 0; i < visOrfs.length; i++) {
    const sc = visOrfs[i][14];
    if (sc !== null && sc !== undefined && sc > maxScore) maxScore = sc;
  }

  for (let i = 0; i < visOrfs.length; i++) {
    const g = visOrfs[i];
    const hmmName = g[9];
    const sc = g[14];
    if (!hmmName && (sc === null || sc === undefined)) continue;
    const x1 = xOf(g[2]);
    const x2 = xOf(g[3]);
    const bw = Math.max(2, x2 - x1);
    const norm = sc !== null && sc !== undefined ? Math.min(1, Math.max(0.12, sc / maxScore)) : 0.4;
    const bh = Math.max(3, norm * hmmH);
    const yTop = hmmBot - bh;
    const inSys = g[15] === 1;
    ctx.fillStyle = inSys ? "#1d4ed8" : "#0284c7";
    ctx.globalAlpha = inSys ? 0.85 : 0.72;
    ctx.fillRect(x1, yTop, bw, bh);
    ctx.globalAlpha = 1;

    if (span <= 110000 && hmmName && bw >= 16) {
      ctx.fillStyle = "#374151";
      ctx.font = "9px monospace";
      const maxCh = Math.max(4, Math.floor(bw / 5.6));
      const shortNm = hmmName.length > maxCh ? hmmName.slice(0, maxCh - 1) + "…" : hmmName;
      ctx.fillText(shortNm, x1 + 1, Math.max(hmmTop + 8, yTop - 2));
    }
    if (buildHits) {
      state.hitBoxes.push({ kind: "gene", x1, y1: yTop - 2, x2: Math.max(x2, x1 + 5), y2: hmmBot, item: g });
    }
  }

  ctx.fillStyle = "#6b7280";
  ctx.font = "9.5px monospace";
  ctx.textAlign = "right";
  ctx.fillText("Systems (top) / HMM bit-score (bottom)", xMax - 4, track.y + 11);
  ctx.textAlign = "left";
}

function drawFoldseekTrack(ctx, visOrfs, track, xOf, xMin, xMax, span, buildHits) {
  const padT = 16, padB = 12;
  const innerH = track.h - padT - padB;
  const yBot = track.y + track.h - padB;
  const yOf = tm => yBot - Math.max(0, Math.min(1, tm)) * innerH;

  // Baseline
  ctx.strokeStyle = "#d1d5db";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(xMin, yBot);
  ctx.lineTo(xMax, yBot);
  ctx.stroke();

  // Reference lines TM=0.5 (Known) and TM=0.4 (Remote)
  const refs = [
    { val: 0.5, color: "#0f766e", label: "TM 0.5 (Known)" },
    { val: 0.4, color: "#0891b2", label: "TM 0.4 (Remote)" },
  ];
  ctx.font = "9px monospace";
  ctx.textAlign = "right";
  for (let i = 0; i < refs.length; i++) {
    const r = refs[i];
    const yr = yOf(r.val);
    ctx.strokeStyle = r.color;
    ctx.globalAlpha = 0.40;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xMin, yr);
    ctx.lineTo(xMax, yr);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 0.90;
    const tw = ctx.measureText(r.label).width;
    ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
    ctx.fillRect(xMax - tw - 8, yr - 9, tw + 6, 10);
    ctx.fillStyle = r.color;
    ctx.fillText(r.label, xMax - 5, yr - 1.5);
  }
  ctx.textAlign = "left";
  ctx.globalAlpha = 1;

  for (let i = 0; i < visOrfs.length; i++) {
    const g = visOrfs[i];
    const sclass = g[21] || "";
    const p5Norm = g[25];
    const hasP5 = Boolean(g[22]) && p5Norm !== null && p5Norm !== undefined;
    if (!sclass && !hasP5) continue;
    const x1 = xOf(g[2]);
    const x2 = xOf(g[3]);
    const bw = Math.max(2.5, x2 - x1);
    const tm = g[20];
    const fsSys = g[18] || "";
    const fsGene = g[19] || "";

    if ((sclass === "Known_Defense_Fold" || sclass === "Remote_Defense_Fold" ||
         sclass === "Known_Antidefense_Fold" || sclass === "Remote_Antidefense_Fold") && tm !== null && tm !== undefined) {
      const yTop = yOf(tm);
      const bh = Math.max(3, yBot - yTop);
      const isAdf = sclass === "Known_Antidefense_Fold" || sclass === "Remote_Antidefense_Fold";
      if (isAdf) {
        ctx.fillStyle = sclass === "Known_Antidefense_Fold" ? "#9333ea" : "#a855f7";
      } else {
        ctx.fillStyle = sclass === "Known_Defense_Fold" ? "#0f766e" : "#0891b2";
      }
      ctx.globalAlpha = 0.86;
      ctx.fillRect(x1, yTop, bw, bh);
      ctx.globalAlpha = 1;
      if (span <= 130000 && bw >= 12) {
        const lbl = (isAdf ? "[ADF] " : "") + (fsGene || fsSys);
        ctx.fillStyle = isAdf ? "#6b21a8" : "#0f172a";
        ctx.font = "9px monospace";
        const maxCh = Math.max(5, Math.floor((bw + 16) / 5.5));
        const shortLbl = lbl.length > maxCh ? lbl.slice(0, maxCh - 1) + "…" : lbl;
        ctx.fillText(shortLbl, x1 + 1, Math.max(track.y + 10, yTop - 2.5));
      }
      if (buildHits) {
        state.hitBoxes.push({ kind: "gene", x1, y1: yTop - 3, x2: Math.max(x2, x1 + 6), y2: yBot, item: g });
      }
    } else if (hasP5) {
      // ProstT5 3Di Foldseek fallback (for >1050aa OOM giants, ProstT5-only rescues, or smart-mode hits)
      const yTop = yOf(p5Norm);
      const bh = Math.max(4, yBot - yTop);
      const isAdf = String(g[26] || "").toLowerCase() === "antidefense";
      ctx.fillStyle = isAdf ? "#f3e8ff" : "#ccfbf1";
      ctx.fillRect(x1, yTop, bw, bh);
      ctx.strokeStyle = isAdf ? "#9333ea" : "#0d9488";
      ctx.lineWidth = 1.3;
      ctx.strokeRect(x1, yTop, bw, bh);
      if (span <= 130000 && bw >= 12) {
        const lbl = (isAdf ? "[3Di ADF] " : "[3Di] ") + (g[23] || g[22]);
        ctx.fillStyle = isAdf ? "#6b21a8" : "#0f766e";
        ctx.font = "9px monospace";
        const maxCh = Math.max(5, Math.floor((bw + 16) / 5.5));
        const shortLbl = lbl.length > maxCh ? lbl.slice(0, maxCh - 1) + "…" : lbl;
        ctx.fillText(shortLbl, x1 + 1, Math.max(track.y + 10, yTop - 2.5));
      }
      if (buildHits) {
        state.hitBoxes.push({ kind: "gene", x1, y1: yTop - 3, x2: Math.max(x2, x1 + 6), y2: yBot, item: g });
      }
    } else if (sclass === "Putative_Novel_Fold") {
      // Crisp hollow crimson block on baseline so putative novel folds stand out cleanly
      const mh = 12;
      const yTop = yBot - mh;
      ctx.fillStyle = "#fff1f2";
      ctx.fillRect(x1, yTop, bw, mh);
      ctx.strokeStyle = "#e11d48";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(x1, yTop, bw, mh);
      if (span <= 95000 && bw >= 18) {
        ctx.fillStyle = "#be123c";
        ctx.font = "8.5px monospace";
        ctx.fillText("Novel", x1 + 2, yTop - 2.5);
      }
      if (buildHits) {
        state.hitBoxes.push({ kind: "gene", x1, y1: yTop - 3, x2: Math.max(x2, x1 + 6), y2: yBot, item: g });
      }
    } else if (sclass === "Known_NotInDB") {
      const mh = 10;
      const yTop = yBot - mh;
      ctx.fillStyle = "#eff6ff";
      ctx.fillRect(x1, yTop, bw, mh);
      ctx.strokeStyle = "#93c5fd";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x1, yTop, bw, mh);
      if (span <= 95000 && bw >= 24) {
        ctx.fillStyle = "#64748b";
        ctx.font = "8px monospace";
        ctx.fillText("NoDB", x1 + 2, yTop - 2);
      }
      if (buildHits) {
        state.hitBoxes.push({ kind: "gene", x1, y1: yTop - 3, x2: Math.max(x2, x1 + 6), y2: yBot, item: g });
      }
    } else if (sclass === "LowConf_Structure" || sclass === "Not_Folded") {
      const mh = 6;
      const yTop = yBot - mh;
      ctx.fillStyle = "#cbd5e1";
      ctx.fillRect(x1, yTop, bw, mh);
      if (buildHits) {
        state.hitBoxes.push({ kind: "gene", x1, y1: yTop - 2, x2: Math.max(x2, x1 + 5), y2: yBot, item: g });
      }
    }
  }
}

function drawScoreTrack(ctx, visOrfs, track, xOf, xMin, xMax, colIdx, yMinVal, yMaxVal, cutoffs, lineColor, buildHits) {
  const padT = 14, padB = 10;
  const innerH = track.h - padT - padB;
  const invRange = 1 / (yMaxVal - yMinVal);
  const yOf = v => {
    const clamped = v < yMinVal ? yMinVal : (v > yMaxVal ? yMaxVal : v);
    return track.y + padT + (1 - (clamped - yMinVal) * invRange) * innerH;
  };
  const yZero = yOf(0);

  // Subtle y=0 baseline
  ctx.strokeStyle = "#e5e7eb";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(xMin, yZero);
  ctx.lineTo(xMax, yZero);
  ctx.stroke();

  // Dashed threshold reference lines (drawn behind data line)
  for (let i = 0; i < cutoffs.length; i++) {
    const c = cutoffs[i];
    const yc = yOf(c.val);
    ctx.strokeStyle = c.color;
    ctx.globalAlpha = 0.36;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xMin, yc);
    ctx.lineTo(xMax, yc);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.globalAlpha = 1;

  // Ordered points at ORF midpoints
  const pts = [];
  for (let i = 0; i < visOrfs.length; i++) {
    const g = visOrfs[i];
    const v = g[colIdx];
    if (v === null || v === undefined) continue;
    pts.push({
      x: (xOf(g[2]) + xOf(g[3])) * 0.5,
      y: yOf(v),
      v,
      tier: g[5],
      g,
    });
  }

  if (pts.length > 0) {
    // Very light translucent area fill to y=0 for clean readability on pure white
    if (pts.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(pts[0].x, yZero);
      for (let i = 0; i < pts.length; i++) {
        ctx.lineTo(pts[i].x, pts[i].y);
      }
      ctx.lineTo(pts[pts.length - 1].x, yZero);
      ctx.closePath();
      ctx.fillStyle = lineColor;
      ctx.globalAlpha = 0.08;
      ctx.fill();
      ctx.globalAlpha = 1;

      // Crisp main polyline
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i].x, pts[i].y);
      }
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 1.5;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
    }

    // Highlight candidate genes (tier > 0) as crisp colored dots along the line
    const dense = pts.length > 450;
    const dotR = dense ? 2.4 : 3.2;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.tier > 0) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, dotR, 0, Math.PI * 2);
        ctx.fillStyle = TIER_COLORS[p.tier];
        ctx.fill();
        if (!dense) {
          ctx.lineWidth = 1;
          ctx.strokeStyle = "#ffffff";
          ctx.stroke();
        }
        if (buildHits) {
          state.hitBoxes.push({
            kind: "gene",
            x1: p.x - 5, y1: p.y - 5, x2: p.x + 5, y2: p.y + 5,
            item: p.g,
          });
        }
      } else if (!dense && pts.length <= 160) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.7, 0, Math.PI * 2);
        ctx.fillStyle = lineColor;
        ctx.globalAlpha = 0.55;
        ctx.fill();
        ctx.globalAlpha = 1;
        if (buildHits) {
          state.hitBoxes.push({
            kind: "gene",
            x1: p.x - 4, y1: p.y - 4, x2: p.x + 4, y2: p.y + 4,
            item: p.g,
          });
        }
      }
    }
  }

  // Subtle left Y-axis range labels inside plot edge
  ctx.fillStyle = "#9ca3af";
  ctx.font = "8.5px monospace";
  ctx.textAlign = "left";
  ctx.fillText(String(yMaxVal), xMin + 4, track.y + padT + 4);
  ctx.fillText("0", xMin + 4, yZero - 2);
  ctx.fillText(String(yMinVal), xMin + 4, track.y + track.h - padB + 2);

  // Cutoff labels on right edge above the line
  ctx.textAlign = "right";
  ctx.font = "9.5px monospace";
  for (let i = 0; i < cutoffs.length; i++) {
    const c = cutoffs[i];
    const yc = yOf(c.val);
    const tw = ctx.measureText(c.label).width;
    ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
    ctx.fillRect(xMax - tw - 8, yc - 9, tw + 6, 10);
    ctx.fillStyle = c.color;
    ctx.globalAlpha = 0.92;
    ctx.fillText(c.label, xMax - 5, yc - 1.5);
  }
  ctx.textAlign = "left";
  ctx.globalAlpha = 1;
}

function drawTrackLabel(ctx, track, title, sub, color) {
  ctx.fillStyle = color;
  ctx.font = "600 10.5px sans-serif";
  ctx.fillText(title, 8, track.y + 19);
  ctx.fillStyle = "#9ca3af";
  ctx.font = "9.5px monospace";
  ctx.fillText(sub, 8, track.y + 33);
}

function renderTracks() {
  const ctx = state.trCtx;
  if (!ctx) return;
  const w = state.trW, h = TR_H;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const buildHits = !state.dragging;
  if (buildHits) state.hitBoxes = [];
  if (!state.contig) return;

  const plotW = w - PAD_L - PAD_R;
  const span = Math.max(1, state.viewEnd - state.viewStart);
  const scale = plotW / span;
  const xOf = bp => PAD_L + (bp - state.viewStart) * scale;

  const hasFasta = Boolean(state.fastaSeqs[state.contig]);
  const showML = state.hasGclr || state.hasDp;
  const showDF = state.hasDfTrack;
  const showFS = state.hasFoldseek;

  let tracks;
  if (showML && showFS) {
    tracks = {
      ruler: { y: 0,   h: 30 },
      sys:   { y: 30,  h: 64 },
      genes: { y: 94,  h: 92 },
      df:    { y: 186, h: 98 },
      gclr:  { y: 284, h: 102 },
      dp:    { y: 386, h: 102 },
      fs:    { y: 488, h: 120 },
    };
  } else if (showML) {
    tracks = {
      ruler: { y: 0,   h: 32 },
      sys:   { y: 32,  h: 72 },
      genes: { y: 104, h: 106 },
      df:    { y: 210, h: 120 },
      gclr:  { y: 330, h: 138 },
      dp:    { y: 468, h: 140 },
      fs:    null,
    };
  } else if (showDF) {
    tracks = {
      ruler: { y: 0,   h: 34 },
      sys:   { y: 34,  h: 88 },
      genes: { y: 122, h: 240 },
      df:    { y: 362, h: 246 },
      gclr:  null,
      dp:    null,
      fs:    null,
    };
  } else {
    tracks = {
      ruler: { y: 0,   h: 36 },
      sys:   { y: 36,  h: 80 },
      genes: { y: 116, h: 492 },
      df:    null,
      gclr:  null,
      dp:    null,
      fs:    null,
    };
  }

  const trackList = [tracks.sys, tracks.genes, tracks.df, tracks.gclr, tracks.dp, tracks.fs].filter(Boolean);
  ctx.strokeStyle = "#e5e7eb";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i < trackList.length; i++) {
    ctx.moveTo(0, trackList[i].y);
    ctx.lineTo(w, trackList[i].y);
  }
  ctx.moveTo(PAD_L, 0);
  ctx.lineTo(PAD_L, h);
  ctx.stroke();

  // Ruler + light vertical grid
  const rawStep = span / 8;
  const mag = Math.pow(10, Math.floor(Math.log10(Math.max(1, rawStep))));
  const nice = [1, 2, 5, 10].find(m => m * mag >= rawStep) * mag;
  const firstTick = Math.ceil(state.viewStart / nice) * nice;
  ctx.font = "10px monospace";
  ctx.strokeStyle = "#f3f4f6";
  ctx.beginPath();
  for (let bp = firstTick; bp <= state.viewEnd; bp += nice) {
    const x = xOf(bp);
    ctx.moveTo(x, tracks.ruler.h);
    ctx.lineTo(x, h);
  }
  ctx.stroke();

  ctx.fillStyle = "#6b7280";
  ctx.strokeStyle = "#9ca3af";
  ctx.beginPath();
  for (let bp = firstTick; bp <= state.viewEnd; bp += nice) {
    const x = xOf(bp);
    ctx.moveTo(x, tracks.ruler.h - 5);
    ctx.lineTo(x, tracks.ruler.h);
    const lbl = bp >= 1e6 ? (bp / 1e6).toFixed(3) + "M" : (bp >= 1e3 ? (bp / 1e3).toFixed(1) + "k" : bp + "");
    ctx.fillText(lbl, x + 3, 14);
  }
  ctx.stroke();

  ctx.fillStyle = "#374151";
  ctx.font = "600 10.5px sans-serif";
  ctx.fillText("COORD", 8, 16);

  ctx.save();
  ctx.beginPath();
  ctx.rect(PAD_L, 0, plotW, h);
  ctx.clip();

  // DNA base letters when zoomed <= 260 bp
  if (hasFasta && span <= 260) {
    const seq = state.fastaSeqs[state.contig];
    const bStart = Math.max(1, Math.floor(state.viewStart));
    const bEnd = Math.min(seq.length, Math.ceil(state.viewEnd));
    const pxPerBp = scale;
    ctx.font = "700 10px monospace";
    for (let bp = bStart; bp <= bEnd; bp++) {
      const ch = seq[bp - 1];
      const x = xOf(bp);
      ctx.fillStyle = BASE_COLORS[ch] || "#9ca3af";
      ctx.fillRect(x, 18, Math.max(1, pxPerBp - 0.5), 13);
      if (pxPerBp >= 7) {
        ctx.fillStyle = "#ffffff";
        ctx.fillText(ch, x + pxPerBp * 0.2, 28);
      }
    }
  }

  // Track 1: Integrated Systems / Loci
  const allSys = state.systemsByContig[state.contig] || [];
  let visSysCount = 0;
  const laneEnds = [-1e9, -1e9];
  for (let i = 0; i < allSys.length; i++) {
    const s = allSys[i];
    if (s.start > state.viewEnd) break;
    if (s.end < state.viewStart) continue;
    visSysCount++;
    const x1 = Math.max(PAD_L, xOf(s.start));
    const x2 = Math.min(w - PAD_R, Math.max(x1 + 4, xOf(s.end)));
    const label = s.source === "DefenseFinder" ? `${s.type}${s.subtype && s.subtype !== s.type ? " (" + s.subtype + ")" : ""}` : s.id;
    const estRight = x1 + Math.max(x2 - x1, label.length * 6.0 + 10);
    let lane = 0;
    if (x1 < laneEnds[0] && x1 >= laneEnds[1]) lane = 1;
    else if (x1 < laneEnds[0] && x1 < laneEnds[1]) lane = laneEnds[0] <= laneEnds[1] ? 0 : 1;
    laneEnds[lane] = estRight;

    const y = tracks.sys.y + 13 + lane * 27;
    const bh = 15;
    const isIdmSys = isIslandDarkMatter(s);
    const col = isIdmSys ? "#4f46e5" : (TIER_COLORS[s.tier_idx] || "#9ca3af");
    const isSel = s.id === state.selectedSystemId;

    if (isIdmSys) {
      ctx.fillStyle = "#eef2ff";
      ctx.fillRect(x1, y, x2 - x1, bh);
      ctx.strokeStyle = isSel ? "#111827" : "#4f46e5";
      ctx.lineWidth = isSel ? 1.8 : 1.2;
      ctx.setLineDash([3, 2]);
      ctx.strokeRect(x1, y, x2 - x1, bh);
      ctx.setLineDash([]);
    } else {
      ctx.fillStyle = col;
      ctx.globalAlpha = isSel ? 0.95 : 0.80;
      ctx.fillRect(x1, y, x2 - x1, bh);
      ctx.globalAlpha = 1;
      if (isSel) {
        ctx.strokeStyle = "#111827";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x1 - 1, y - 1, x2 - x1 + 2, bh + 2);
      }
    }
    if (span < 900000 || s.tier_idx <= 2) {
      ctx.fillStyle = isIdmSys ? "#4338ca" : "#111827";
      ctx.font = "600 9.5px sans-serif";
      ctx.fillText(isIdmSys ? `◇ ${s.id}` : label, x1 + 2, y - 2.5);
    }
    if (buildHits) {
      state.hitBoxes.push({ kind: "system", x1, y1: y, x2: Math.max(x2, x1 + 10), y2: y + bh, item: s });
    }
  }

  // Track 2: ORFs (binary-search sliced for 60fps panning)
  const visOrfs = sliceVisibleOrfs(DATA.orfs[state.contig] || [], state.viewStart, state.viewEnd);
  const yPlus = tracks.genes.y + Math.round(tracks.genes.h * 0.34);
  const yMinus = tracks.genes.y + Math.round(tracks.genes.h * 0.70);
  ctx.strokeStyle = "#f3f4f6";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(PAD_L, yPlus); ctx.lineTo(w - PAD_R, yPlus);
  ctx.moveTo(PAD_L, yMinus); ctx.lineTo(w - PAD_R, yMinus);
  ctx.stroke();
  ctx.setLineDash([]);

  const isGeneric = DATA.mode === "gff3_generic";
  ctx.font = "9.5px monospace";
  for (let i = 0; i < visOrfs.length; i++) {
    const g = visOrfs[i];
    const x1 = xOf(g[2]);
    const x2 = xOf(g[3]);
    const strand = g[4];
    const tierIdx = g[5];
    const isIdmOrf = Boolean(g[27]);
    const yMid = strand >= 0 ? yPlus : yMinus;
    const halfH = (tierIdx > 0 || isIdmOrf || isGeneric) ? 9.5 : 6;
    const col = tierIdx > 0
      ? TIER_COLORS[tierIdx]
      : (isIdmOrf ? "#c7d2fe" : (isGeneric ? (strand >= 0 ? "#2563eb" : "#6366f1") : "#d1d5db"));
    drawGeneArrow(ctx, x1, x2, yMid, halfH, strand, col);
    if (isIdmOrf && (x2 - x1) >= 3) {
      ctx.strokeStyle = "#4f46e5";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([2.5, 1.5]);
      ctx.strokeRect(x1, yMid - halfH, Math.max(2, x2 - x1), halfH * 2);
      ctx.setLineDash([]);
    }

    const isStarTag = Boolean(g[13] && String(g[13]).startsWith("★ "));
    if (isStarTag) {
      ctx.strokeStyle = "#e11d48";
      ctx.lineWidth = 2.0;
      ctx.strokeRect(x1 - 1, yMid - halfH - 1, Math.max(3, x2 - x1) + 2, halfH * 2 + 2);
      ctx.fillStyle = "#e11d48";
      ctx.font = "700 10px sans-serif";
      ctx.fillText(g[13], x1, strand >= 0 ? yMid - halfH - 4 : yMid + halfH + 11);
      ctx.font = "9.5px monospace";
    } else if (span <= 95000 && (x2 - x1) >= 22) {
      const lbl = g[8] || g[9] || g[13] || g[0].split("_").pop();
      ctx.fillStyle = (tierIdx > 0 || isGeneric) ? "#111827" : (isIdmOrf ? "#4338ca" : "#6b7280");
      const maxChars = Math.max(3, Math.floor((x2 - x1) / 5.9));
      const shortLbl = lbl.length > maxChars ? lbl.slice(0, maxChars - 1) + "…" : lbl;
      ctx.fillText(shortLbl, x1 + 2, strand >= 0 ? yMid - halfH - 2.5 : yMid + halfH + 9.5);
    }
    if (buildHits) {
      state.hitBoxes.push({
        kind: "gene", x1, y1: yMid - halfH - 2, x2: Math.max(x2, x1 + 4), y2: yMid + halfH + 2, item: g
      });
    }
  }

  // Track 3: Dedicated DefenseFinder track
  if (tracks.df) {
    drawDefenseFinderTrack(
      ctx, visOrfs, state.dfSystemsByContig[state.contig] || [],
      tracks.df, xOf, PAD_L, w - PAD_R, span, buildHits
    );
  }

  // Track 4: GeneCLR-DF (line chart)
  if (tracks.gclr) {
    drawScoreTrack(ctx, visOrfs, tracks.gclr, xOf, PAD_L, w - PAD_R, 6, -15, 20, [
      { val: DATA.cutoffs.gclr_fdr01, color: "#dc2626", label: "FDR 0.1% (8.18)" },
      { val: DATA.cutoffs.gclr_fdr1,  color: "#d97706", label: "FDR 1% (-0.74)" },
      { val: DATA.cutoffs.gclr_f1,    color: "#7c3aed", label: "F1 (-4.74)" },
    ], "#7c3aed", buildHits);
  }

  // Track 5: DefensePredictor (line chart)
  if (tracks.dp) {
    drawScoreTrack(ctx, visOrfs, tracks.dp, xOf, PAD_L, w - PAD_R, 7, -12, 15, [
      { val: DATA.cutoffs.dp_strict,    color: "#dc2626", label: `Strict (${DATA.cutoffs.dp_strict})` },
      { val: DATA.cutoffs.dp_standard,  color: "#d97706", label: `Std (${DATA.cutoffs.dp_standard})` },
      { val: DATA.cutoffs.dp_sensitive, color: "#7c3aed", label: `Sens (${DATA.cutoffs.dp_sensitive})` },
    ], "#ea580c", buildHits);
  }

  // Track 6: Dedicated Foldseek Defense Structural Track
  if (tracks.fs) {
    drawFoldseekTrack(ctx, visOrfs, tracks.fs, xOf, PAD_L, w - PAD_R, span, buildHits);
  }

  ctx.restore();

  drawTrackLabel(ctx, tracks.sys,   "INTEGRATED", `${visSysCount} loci`, "#111827");
  drawTrackLabel(ctx, tracks.genes, "ORFs",       "+ / - strand", "#111827");
  if (tracks.df)   drawTrackLabel(ctx, tracks.df,   "DefFinder", "Sys + HMM",   "#1d4ed8");
  if (tracks.gclr) drawTrackLabel(ctx, tracks.gclr, "GeneCLR",   "logit",       "#374151");
  if (tracks.dp)   drawTrackLabel(ctx, tracks.dp,   "DefPred",   "log-odds",    "#374151");
  if (tracks.fs)   drawTrackLabel(ctx, tracks.fs,   "Foldseek",  "Defense TM",  "#0f766e");
}

function scheduleRender() {
  if (state.rafId) return;
  state.rafId = requestAnimationFrame(() => {
    state.rafId = 0;
    coordLabel.textContent = state.contig
      ? `${state.contig}:${fmtBp(state.viewStart)}-${fmtBp(state.viewEnd)}  (${fmtSpan(state.viewEnd - state.viewStart)})`
      : "";
    renderOverview();
    renderTracks();
  });
}

function clampView(start, end) {
  const maxLen = DATA.contig_lengths[state.contig] || 1;
  const minSpan = state.fastaSeqs[state.contig] ? 60 : 1200;
  const span = Math.max(minSpan, Math.min(maxLen, end - start));
  const s = Math.max(1, Math.min(maxLen - span + 1, start));
  return [s, s + span];
}

function setView(start, end) {
  if (!state.contig) return;
  const [s, e] = clampView(start, end);
  state.viewStart = s;
  state.viewEnd = e;
  scheduleRender();
}

function resetView() {
  if (!state.contig) return;
  setView(1, DATA.contig_lengths[state.contig] || 1);
}

function jumpToSystem(sys) {
  state.selectedSystemId = sys.id;
  if (state.contig !== sys.contig) {
    state.contig = sys.contig;
    document.getElementById("contigSelect").value = sys.contig;
  }
  const pad = Math.max(10000, Math.round((sys.end - sys.start) * 2.5));
  setView(sys.start - pad, sys.end + pad);
  highlightActiveRow();
}

function parseFastaText(text) {
  const seqs = {};
  let name = null, chunks = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    if (line[0] === ">") {
      if (name !== null) seqs[name] = chunks.join("").toUpperCase();
      name = line.slice(1).split(/\s+/)[0];
      chunks = [];
    } else if (name !== null) {
      chunks.push(line);
    }
  }
  if (name !== null) seqs[name] = chunks.join("").toUpperCase();
  return seqs;
}

function parseGff3Text(text, filename) {
  const lines = text.split(/\r?\n/);
  const seqLengths = {};
  const orfsByContig = {};
  const systems = [];
  const contigOrder = [];
  const contigSet = new Set();
  const seenCdsKey = new Set();
  let embeddedFasta = null;

  const ensureContig = c => {
    if (!contigSet.has(c)) { contigSet.add(c); contigOrder.push(c); orfsByContig[c] = []; }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    if (line.startsWith("##FASTA") || line.startsWith("## FASTA")) {
      embeddedFasta = parseFastaText(lines.slice(i + 1).join("\n"));
      break;
    }
    if (line.startsWith("##sequence-region")) {
      const p = line.trim().split(/\s+/);
      if (p.length >= 4) {
        ensureContig(p[1]);
        const endNum = parseInt(p[3], 10);
        if (!Number.isNaN(endNum)) seqLengths[p[1]] = Math.max(seqLengths[p[1]] || 0, endNum);
      }
      continue;
    }
    if (line[0] === "#") continue;
    const cols = line.split("\t");
    if (cols.length < 9) continue;
    const seqid = cols[0].trim();
    const source = cols[1].trim();
    const ftype = cols[2].trim();
    const start = parseInt(cols[3], 10);
    const end = parseInt(cols[4], 10);
    const strand = cols[6].trim() === "-" ? -1 : 1;
    if (Number.isNaN(start) || Number.isNaN(end)) continue;

    ensureContig(seqid);
    seqLengths[seqid] = Math.max(seqLengths[seqid] || 0, end);

    const attrs = {};
    for (const part of cols[8].split(";")) {
      const eq = part.indexOf("=");
      if (eq > 0) attrs[part.slice(0, eq).trim()] = decodeAttr(part.slice(eq + 1).trim());
    }

    const tierStr = attrs.tier || "Not_Candidate";
    const tierIdx = TIER_STR_TO_IDX[tierStr] ?? 0;

    if (ftype === "defense_system" || ftype === "region" || ftype === "operon" || ftype === "prophage" || ftype === "mobile_genetic_element") {
      if (ftype === "region" && start === 1 && end >= (seqLengths[seqid] || 0) - 5) continue;
      const gids = attrs.gene_ids || "";
      const nGenes = gids ? gids.split(",").filter(Boolean).length : 1;
      systems.push({
        id: attrs.ID || attrs.Name || `${ftype}_${seqid}_${start}`,
        source: attrs.source || source || "GFF3",
        tier: tierStr === "Not_Candidate" ? ftype : tierStr,
        tier_idx: tierIdx > 0 ? tierIdx : 1,
        type: attrs.type || ftype,
        subtype: attrs.subtype || "",
        contig: seqid,
        start, end, n_genes: nGenes,
        gene_ids: gids,
        gene_names: attrs.product || attrs.Name || "",
        tools: (attrs.supporting_tools || "").replace(/,/g, ";"),
        max_gclr: attrs.max_geneclr_logit ? parseFloat(attrs.max_geneclr_logit) : null,
        max_dp: attrs.max_dp_log_odds ? parseFloat(attrs.max_dp_log_odds) : null,
        adj_n: 0, adj_genes: "",
      });
      continue;
    }

    if (ftype === "CDS" || ftype === "gene" || ftype === "tRNA" || ftype === "rRNA" || ftype === "ncRNA" || ftype === "CRISPR") {
      const key = `${seqid}:${start}:${end}:${strand}`;
      if (ftype === "gene" && seenCdsKey.has(key)) continue;
      if (ftype === "CDS") seenCdsKey.add(key);

      const gid = attrs.gene_id || attrs.locus_tag || attrs.ID || attrs.Name || `${seqid}_${start}`;
      const gclr = attrs.geneclr_logit !== undefined ? parseFloat(attrs.geneclr_logit) : null;
      const dp = attrs.dp_mean_log_odds !== undefined ? parseFloat(attrs.dp_mean_log_odds) : null;
      const dfName = attrs.df_gene_name || attrs.gene || attrs.Name || "";
      const hmmName = attrs.df_hmm_best_name || "";
      const product = attrs.product || (ftype !== "CDS" ? ftype : "");
      const tools = (attrs.supporting_tools || "").replace(/,/g, ";");
      const locus = attrs.Parent || "";
      const aaLen = Math.max(1, Math.floor((end - start + 1) / 3));
      const inDf = tierIdx === 1 ? 1 : 0;

      const list = orfsByContig[seqid];
      if (ftype === "CDS" && list.length > 0) {
        const last = list[list.length - 1];
        if (last[2] === start && last[3] === end && last[4] === strand) list.pop();
      }
      list.push([
        gid, list.length + 1, start, end, strand, tierIdx,
        Number.isFinite(gclr) ? gclr : null,
        Number.isFinite(dp) ? dp : null,
        dfName, hmmName, tools, locus, aaLen, product,
        hmmName ? 100 : null, inDf, ""
      ]);
    }
  }

  for (const c of contigOrder) {
    orfsByContig[c].sort((a, b) => a[2] - b[2] || a[3] - b[3]);
    orfsByContig[c].forEach((g, idx) => { g[1] = idx + 1; });
  }

  let tableItems = systems;
  let isFeatureTable = false;
  if (tableItems.length === 0) {
    isFeatureTable = true;
    tableItems = [];
    for (const c of contigOrder) {
      for (const g of orfsByContig[c]) {
        tableItems.push({
          id: g[0], source: "GFF3", tier: TIER_NAMES[g[5]], tier_idx: g[5],
          type: g[8] || "CDS", subtype: "", contig: c, start: g[2], end: g[3],
          n_genes: 1, gene_ids: g[0], gene_names: g[13] || g[9] || g[8] || "",
          tools: g[10] || (g[4] >= 0 ? "+" : "-"), max_gclr: g[6], max_dp: g[7],
          adj_n: 0, adj_genes: "",
        });
      }
    }
  }

  const totalOrfs = contigOrder.reduce((acc, c) => acc + orfsByContig[c].length, 0);
  const tierCounts = {};
  for (const c of contigOrder) {
    for (const g of orfsByContig[c]) {
      const tn = TIER_NAMES[g[5]];
      tierCounts[tn] = (tierCounts[tn] || 0) + 1;
    }
  }

  return {
    data: {
      mode: isFeatureTable ? "gff3_generic" : "gff3_systems",
      sample: filename.replace(/\.(gff3?|gtf)$/i, ""),
      summary: {
        sample: filename, total_orfs: totalOrfs, tier_counts: tierCounts,
        n_df_systems: systems.filter(s => s.tier_idx === 1).length,
        n_novel_tier2_loci: systems.filter(s => s.tier_idx === 2).length,
        n_novel_tier3_loci: systems.filter(s => s.tier_idx === 3).length,
        n_novel_tier4_loci: systems.filter(s => s.tier_idx === 4).length,
      },
      contigs: contigOrder, contig_lengths: seqLengths,
      orfs: orfsByContig, systems: tableItems, cutoffs: DATA.cutoffs,
    },
    embeddedFasta,
  };
}

function loadParsedGff(txt, name) {
  const parsed = parseGff3Text(txt, name);
  DATA = parsed.data;
  state.selectedSystemId = null;
  if (parsed.embeddedFasta && Object.keys(parsed.embeddedFasta).length > 0) {
    state.fastaSeqs = parsed.embeddedFasta;
    for (const [c, seq] of Object.entries(state.fastaSeqs)) {
      DATA.contig_lengths[c] = Math.max(DATA.contig_lengths[c] || 0, seq.length);
      if (!DATA.contigs.includes(c)) { DATA.contigs.push(c); DATA.orfs[c] = []; }
    }
  }
}

function loadParsedFasta(txt, name, replaceIfEmpty) {
  const seqs = parseFastaText(txt);
  const names = Object.keys(seqs);
  if (!names.length) { alert("No FASTA records found in " + name); return; }
  state.fastaSeqs = seqs;
  if (replaceIfEmpty && DATA.contigs.length === 0) {
    DATA = {
      mode: "fasta_only",
      sample: name.replace(/\.(fna|fa|fasta|fas)$/i, ""),
      summary: { total_orfs: 0, tier_counts: {} },
      contigs: names, contig_lengths: {}, orfs: {}, systems: [], cutoffs: DATA.cutoffs,
    };
  }
  for (const c of names) {
    DATA.contig_lengths[c] = Math.max(DATA.contig_lengths[c] || 0, seqs[c].length);
    if (!DATA.contigs.includes(c)) { DATA.contigs.push(c); DATA.orfs[c] = []; }
  }
}

async function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  let gffFile = null, fastaFile = null;
  for (const f of files) {
    const low = f.name.toLowerCase();
    if (low.endsWith(".gff") || low.endsWith(".gff3") || low.endsWith(".gtf")) gffFile = f;
    else if (low.endsWith(".fna") || low.endsWith(".fa") || low.endsWith(".fasta") || low.endsWith(".fas")) fastaFile = f;
  }
  if (!gffFile && !fastaFile) { alert("Please select .gff/.gff3 and/or .fna/.fa/.fasta files."); return; }
  if (gffFile) loadParsedGff(await gffFile.text(), gffFile.name);
  if (fastaFile) loadParsedFasta(await fastaFile.text(), fastaFile.name, !gffFile);
  refreshFullApp();
}

async function loadServerPath(filePath) {
  const res = await fetch("/api/file?path=" + encodeURIComponent(filePath));
  if (!res.ok) { alert("Failed to load " + filePath); return; }
  const txt = await res.text();
  const base = filePath.split("/").pop();
  const low = base.toLowerCase();
  if (low.endsWith(".gff") || low.endsWith(".gff3") || low.endsWith(".gtf")) loadParsedGff(txt, base);
  else if (low.endsWith(".fna") || low.endsWith(".fa") || low.endsWith(".fasta") || low.endsWith(".fas")) loadParsedFasta(txt, base, true);
  refreshFullApp();
}

function fmtSize(bytes) {
  if (!bytes) return "";
  if (bytes >= 1e6) return (bytes / 1e6).toFixed(1) + " MB";
  if (bytes >= 1e3) return (bytes / 1e3).toFixed(1) + " KB";
  return bytes + " B";
}

async function openServerDir(dirPath) {
  const url = "/api/list" + (dirPath ? ("?dir=" + encodeURIComponent(dirPath)) : "");
  const res = await fetch(url);
  const data = await res.json();
  if (data.error) { alert(data.error); return; }
  state.serverCwd = data.cwd;
  document.getElementById("srvDirInput").value = data.cwd;
  const listEl = document.getElementById("srvFileList");
  listEl.innerHTML = data.entries.map(e => {
    const low = e.name.toLowerCase();
    const cls = e.is_dir ? "srv-dir" : (low.endsWith(".gff") || low.endsWith(".gff3") || low.endsWith(".gtf") ? "srv-gff" : "srv-fa");
    return `<div class="srv-row" data-path="${e.path.replace(/"/g, "&quot;")}" data-dir="${e.is_dir ? 1 : 0}">
      <span class="${cls}">${e.name}</span>
      <span class="srv-size">${fmtSize(e.size)}</span>
    </div>`;
  }).join("");
  listEl.querySelectorAll(".srv-row").forEach(row => {
    row.onclick = async () => {
      const p = row.dataset.path;
      if (row.dataset.dir === "1") openServerDir(p);
      else {
        document.getElementById("serverModal").style.display = "none";
        await loadServerPath(p);
      }
    };
  });
}

async function initServerMode() {
  if (window.location.protocol !== "http:" && window.location.protocol !== "https:") return;
  try {
    const res = await fetch("/api/init");
    if (!res.ok) return;
    const info = await res.json();
    if (!info.server_mode) return;
    state.serverMode = true;
    state.serverCwd = info.cwd || "";
    document.getElementById("btnServerBrowse").style.display = "inline-block";
    document.getElementById("btnOpenFiles").classList.remove("primary");
    document.getElementById("btnOpenOverlay").textContent = "Browse Server GFF3 / FASTA Files...";
    if (info.initial_gff) await loadServerPath(info.initial_gff);
    if (info.initial_fasta) await loadServerPath(info.initial_fasta);
  } catch (_e) {}
}

function isFoldseekOnly(s) {
  return Boolean(s && String(s.tools || "").trim() === "ProstT5-Foldseek");
}
function isIslandDarkMatter(s) {
  return Boolean(s && s.source === "Island_DarkMatter");
}

function refreshFullApp() {
  indexData();
  state.contig = DATA.contigs[0] || "";
  document.getElementById("emptyOverlay").style.display = DATA.contigs.length === 0 ? "flex" : "none";
  document.getElementById("sampleTitle").textContent = DATA.sample;

  const s = DATA.summary || {};
  const tc = s.tier_counts || {};
  const fsOnlyCount = (DATA.systems || []).filter(isFoldseekOnly).length;
  const idmCount = (DATA.systems || []).filter(isIslandDarkMatter).length;
  const pills = [];
  if (DATA.contigs.length > 0) pills.push([`${fmtBp(s.total_orfs || 0)} ORFs`, ""]);
  if (s.n_df_systems || tc.Tier1_Known_System) pills.push([`DF: ${s.n_df_systems || 0} sys`, "t1"]);
  if (s.n_novel_tier2_loci || tc.Tier2_HighConf_Novel) pills.push([`T2: ${s.n_novel_tier2_loci || 0}`, "t2"]);
  if (s.n_novel_tier3_loci || tc.Tier3_MediumConf_Novel) pills.push([`T3: ${s.n_novel_tier3_loci || 0}`, "t3"]);
  if (s.n_novel_tier4_loci || tc.Tier4_Sensitive_Candidate) pills.push([`T4: ${s.n_novel_tier4_loci || 0}`, "t4"]);
  if (fsOnlyCount > 0) pills.push([`▼ FS-only: ${fsOnlyCount}`, "fs"]);
  if (idmCount > 0) pills.push([`◇ IDM: ${idmCount}`, "idm"]);
  document.getElementById("statsPills").innerHTML =
    pills.map(([txt, cls]) => `<span class="pill ${cls}">${txt}</span>`).join("");

  document.getElementById("tableTitle").innerHTML =
    DATA.mode === "gff3_generic"
      ? `Features (<span id="rowCount">0</span>)`
      : `Systems &amp; Loci (<span id="rowCount">0</span>)`;

  const sel = document.getElementById("contigSelect");
  sel.innerHTML = DATA.contigs.map(c =>
    `<option value="${c}">${c} (${fmtSpan(DATA.contig_lengths[c])})</option>`
  ).join("");
  sel.value = state.contig;

  renderTable();
  if (DATA.contigs.length === 0) {
    coordLabel.textContent = "";
    scheduleRender();
    return;
  }
  const qs = new URLSearchParams(window.location.search);
  const qCtg = qs.get("contig");
  const qStart = Number(qs.get("start"));
  const qEnd = Number(qs.get("end"));
  if (qCtg && DATA.contigs.includes(qCtg) && Number.isFinite(qStart) && Number.isFinite(qEnd) && qEnd > qStart) {
    state.contig = qCtg;
    sel.value = qCtg;
    state.ovBgContig = "";
    const maxLen = DATA.contig_lengths[qCtg] || 1;
    state.viewStart = Math.max(1, qStart);
    state.viewEnd = Math.min(maxLen, qEnd);
    scheduleRender();
    return;
  }
  const firstHighlight = DATA.systems.find(x => x.tier_idx === 1 && DATA.mode !== "gff3_generic")
    || (DATA.mode !== "gff3_generic" ? DATA.systems[0] : null);
  if (firstHighlight) jumpToSystem(firstHighlight);
  else resetView();
}

function showTooltip(ev, hit) {
  let html = "";
  if (hit.kind === "system") {
    const s = hit.item;
    html = `
      <div class="tt-title">${s.id}</div>
      <div class="tt-kv"><span class="tt-k">Tier</span><span class="tt-v">${s.tier}</span></div>
      <div class="tt-kv"><span class="tt-k">Type</span><span class="tt-v">${s.type}${s.subtype && s.subtype !== s.type ? " / " + s.subtype : ""}</span></div>
      <div class="tt-kv"><span class="tt-k">Coords</span><span class="tt-v">${s.contig}:${fmtBp(s.start)}-${fmtBp(s.end)} (${fmtSpan(s.end - s.start)})</span></div>
      <div class="tt-kv"><span class="tt-k">Genes (${s.n_genes})</span><span class="tt-v">${s.gene_ids || "-"}</span></div>
      <div class="tt-kv"><span class="tt-k">Tools</span><span class="tt-v">${s.tools || "-"}</span></div>
      ${(s.max_gclr !== null || s.max_dp !== null) ? `<div class="tt-kv"><span class="tt-k">Max GeneCLR / DP</span><span class="tt-v">${fmtNum(s.max_gclr)} / ${fmtNum(s.max_dp)}</span></div>` : ""}
      ${s.gene_names ? `<div class="tt-kv"><span class="tt-k">Profiles</span><span class="tt-v">${s.gene_names}</span></div>` : ""}
      ${s.adj_n > 0 ? `<div class="tt-kv"><span class="tt-k">Adjacent Novel</span><span class="tt-v">${s.adj_genes}</span></div>` : ""}
    `;
  } else {
    const g = hit.item;
    html = `
      <div class="tt-title">${g[0]} (${g[4] >= 0 ? "+" : "-"}, ${g[12]} aa)</div>
      <div class="tt-kv"><span class="tt-k">Tier</span><span class="tt-v">${g[27] ? "◇ Island Dark Matter" : TIER_NAMES[g[5]]}</span></div>
      <div class="tt-kv"><span class="tt-k">Coords</span><span class="tt-v">${fmtBp(g[2])}-${fmtBp(g[3])} (#${g[1]})</span></div>
      ${g[28] ? `<div class="tt-kv"><span class="tt-k">Island Context</span><span class="tt-v">${g[28]}</span></div>` : ""}
      ${g[11] ? `<div class="tt-kv"><span class="tt-k">Locus</span><span class="tt-v">${g[11]}</span></div>` : ""}
      ${g[10] ? `<div class="tt-kv"><span class="tt-k">Tools</span><span class="tt-v">${g[10]}</span></div>` : ""}
      ${g[8] ? `<div class="tt-kv"><span class="tt-k">DF System Gene</span><span class="tt-v">${g[8]}</span></div>` : ""}
      ${g[9] ? `<div class="tt-kv"><span class="tt-k">DF HMM Best</span><span class="tt-v">${g[9]}${g[14] !== null ? " (score " + fmtNum(g[14], 1) + (g[16] ? ", E=" + g[16] : "") + ")" : ""}</span></div>` : ""}
      ${g[6] !== null ? `<div class="tt-kv"><span class="tt-k">GeneCLR logit</span><span class="tt-v">${fmtNum(g[6], 3)}</span></div>` : ""}
      ${g[7] !== null ? `<div class="tt-kv"><span class="tt-k">DefPred log-odds</span><span class="tt-v">${fmtNum(g[7], 3)}</span></div>` : ""}
      ${g[17] !== null && g[17] !== undefined ? `<div class="tt-kv"><span class="tt-k">ESMFold2 pLDDT</span><span class="tt-v">${fmtNum(g[17], 1)} (${g[21] || "-"})</span></div>` : ""}
      ${g[18] ? `<div class="tt-kv"><span class="tt-k">Foldseek 3D</span><span class="tt-v">${g[18]} / ${g[19]} (TM=${fmtNum(g[20], 3)})</span></div>` : ""}
      ${g[22] ? `<div class="tt-kv"><span class="tt-k">ProstT5 3Di</span><span class="tt-v">${g[26] === "Antidefense" ? "[ADF] " : ""}${g[22]} / ${g[23]} (E=${g[24]})</span></div>` : ""}
      ${g[13] ? `<div class="tt-kv"><span class="tt-k">Product</span><span class="tt-v">${g[13]}</span></div>` : ""}
    `;
  }
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const tx = Math.min(window.innerWidth - 415, ev.clientX + 14);
  const ty = Math.min(window.innerHeight - 230, ev.clientY + 14);
  tooltip.style.left = Math.max(8, tx) + "px";
  tooltip.style.top = Math.max(8, ty) + "px";
}

function bindEvents() {
  const fileInput = document.getElementById("fileInput");
  const openModal = () => {
    document.getElementById("serverModal").style.display = "flex";
    openServerDir(state.serverCwd);
  };
  document.getElementById("btnServerBrowse").onclick = openModal;
  document.getElementById("btnCloseModal").onclick = () => { document.getElementById("serverModal").style.display = "none"; };
  document.getElementById("btnSrvGo").onclick = () => openServerDir(document.getElementById("srvDirInput").value.trim());
  document.getElementById("srvDirInput").addEventListener("keydown", ev => {
    if (ev.key === "Enter") openServerDir(ev.target.value.trim());
  });
  document.getElementById("btnOpenFiles").onclick = () => fileInput.click();
  document.getElementById("btnOpenOverlay").onclick = () => {
    if (state.serverMode) openModal();
    else fileInput.click();
  };
  fileInput.addEventListener("change", () => { handleFiles(fileInput.files); fileInput.value = ""; });

  let dragDepth = 0;
  const dropOverlay = document.getElementById("dropOverlay");
  window.addEventListener("dragenter", ev => { ev.preventDefault(); dragDepth++; dropOverlay.style.display = "flex"; });
  window.addEventListener("dragover", ev => { ev.preventDefault(); });
  window.addEventListener("dragleave", ev => { ev.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (dragDepth === 0) dropOverlay.style.display = "none"; });
  window.addEventListener("drop", ev => {
    ev.preventDefault(); dragDepth = 0; dropOverlay.style.display = "none";
    if (ev.dataTransfer && ev.dataTransfer.files) handleFiles(ev.dataTransfer.files);
  });

  document.getElementById("contigSelect").addEventListener("change", ev => {
    state.contig = ev.target.value;
    resetView();
  });

  // Smooth wheel zoom + horizontal trackpad / Shift+wheel pan
  trCanvas.addEventListener("wheel", ev => {
    ev.preventDefault();
    if (!state.contig) return;
    const rect = trCanvas.getBoundingClientRect();
    const plotW = Math.max(1, rect.width - PAD_L - PAD_R);
    const span = state.viewEnd - state.viewStart;
    if (Math.abs(ev.deltaX) > Math.abs(ev.deltaY) || ev.shiftKey) {
      const delta = Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? ev.deltaX : ev.deltaY;
      const shift = (delta / plotW) * span * 1.1;
      setView(state.viewStart + shift, state.viewEnd + shift);
      return;
    }
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - PAD_L) / plotW));
    const anchor = state.viewStart + frac * span;
    // Continuous smooth exponential zoom factor
    const dy = Math.max(-180, Math.min(180, ev.deltaY));
    const factor = Math.pow(1.0025, dy);
    const newSpan = span * factor;
    setView(anchor - frac * newSpan, anchor + (1 - frac) * newSpan);
  }, { passive: false });

  // Pointer-capture drag for ultra-smooth 60fps horizontal panning
  trCanvas.addEventListener("pointerdown", ev => {
    if (!state.contig || ev.button !== 0) return;
    state.dragging = true;
    state.dragX = ev.clientX;
    state.dragStart = state.viewStart;
    state.dragEnd = state.viewEnd;
    trCanvas.setPointerCapture(ev.pointerId);
    trCanvas.classList.add("dragging");
    tooltip.style.display = "none";
  });
  trCanvas.addEventListener("pointerup", ev => {
    if (!state.dragging) return;
    state.dragging = false;
    try { trCanvas.releasePointerCapture(ev.pointerId); } catch (_e) {}
    trCanvas.classList.remove("dragging");
    scheduleRender(); // Rebuild hitBoxes once drag settles
  });
  trCanvas.addEventListener("pointermove", ev => {
    if (state.dragging) {
      const plotW = Math.max(1, state.trW - PAD_L - PAD_R);
      const dx = ev.clientX - state.dragX;
      const dBp = -(dx / plotW) * (state.dragEnd - state.dragStart);
      setView(state.dragStart + dBp, state.dragEnd + dBp);
      return;
    }
    const rect = trCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let found = null;
    for (let i = state.hitBoxes.length - 1; i >= 0; i--) {
      const b = state.hitBoxes[i];
      if (mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2) { found = b; break; }
    }
    if (found) showTooltip(ev, found);
    else tooltip.style.display = "none";
  });
  trCanvas.addEventListener("pointerleave", () => {
    if (!state.dragging) tooltip.style.display = "none";
  });

  trCanvas.addEventListener("dblclick", ev => {
    const rect = trCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    for (let i = state.hitBoxes.length - 1; i >= 0; i--) {
      const b = state.hitBoxes[i];
      if (b.kind === "system" && mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2) {
        jumpToSystem(b.item);
        return;
      }
    }
  });

  // Dragging or clicking on overview bar pans smoothly too
  let ovDragging = false;
  const ovJump = ev => {
    if (!state.contig) return;
    const rect = ovCanvas.getBoundingClientRect();
    const plotW = Math.max(1, rect.width - PAD_L - PAD_R);
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - PAD_L) / plotW));
    const maxLen = DATA.contig_lengths[state.contig] || 1;
    const center = 1 + frac * maxLen;
    const span = Math.min(maxLen, Math.max(40000, state.viewEnd - state.viewStart));
    setView(center - span / 2, center + span / 2);
  };
  ovCanvas.addEventListener("pointerdown", ev => { ovDragging = true; ovCanvas.setPointerCapture(ev.pointerId); ovJump(ev); });
  ovCanvas.addEventListener("pointermove", ev => { if (ovDragging) ovJump(ev); });
  ovCanvas.addEventListener("pointerup", ev => { ovDragging = false; try { ovCanvas.releasePointerCapture(ev.pointerId); } catch (_e) {} });

  document.getElementById("btnZoomIn").onclick = () => {
    const mid = (state.viewStart + state.viewEnd) / 2;
    const half = (state.viewEnd - state.viewStart) / 4;
    setView(mid - half, mid + half);
  };
  document.getElementById("btnZoomOut").onclick = () => {
    const mid = (state.viewStart + state.viewEnd) / 2;
    const half = (state.viewEnd - state.viewStart);
    setView(mid - half, mid + half);
  };
  document.getElementById("btnPanLeft").onclick = () => {
    const shift = (state.viewEnd - state.viewStart) * 0.3;
    setView(state.viewStart - shift, state.viewEnd - shift);
  };
  document.getElementById("btnPanRight").onclick = () => {
    const shift = (state.viewEnd - state.viewStart) * 0.3;
    setView(state.viewStart + shift, state.viewEnd + shift);
  };
  document.getElementById("btnReset").onclick = resetView;
  document.getElementById("btnJump").onclick = () => {
    const raw = document.getElementById("regionInput").value.trim().replace(/,/g, "");
    const m = raw.match(/^(?:([^:]+):)?(\d+)\s*[-..]\s*(\d+)$/);
    if (!m) return;
    if (m[1] && DATA.contig_lengths[m[1]]) {
      state.contig = m[1];
      document.getElementById("contigSelect").value = m[1];
    }
    setView(parseInt(m[2], 10), parseInt(m[3], 10));
  };

  document.getElementById("tierFilter").addEventListener("change", renderTable);
  document.getElementById("searchBox").addEventListener("input", renderTable);
  document.querySelectorAll("th[data-sort]").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else { state.sortKey = k; state.sortAsc = (k !== "max_gclr" && k !== "max_dp" && k !== "n_genes" && k !== "fs_max_tm"); }
      renderTable();
    });
  });

  window.addEventListener("resize", () => {
    initCanvases();
    scheduleRender();
  });
}

function renderTable() {
  const tf = document.getElementById("tierFilter").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  let rows = DATA.systems.filter(s => {
    if (tf === "FS_ONLY") { if (!isFoldseekOnly(s)) return false; }
    else if (tf === "IDM") { if (!isIslandDarkMatter(s)) return false; }
    else if (tf === "12" && s.tier_idx !== 1 && s.tier_idx !== 2) return false;
    else if (tf !== "ALL" && tf !== "12" && String(s.tier_idx) !== tf) return false;
    if (q) {
      const hay = `${s.id} ${s.type} ${s.subtype} ${s.contig} ${s.gene_ids} ${s.gene_names} ${s.tools} ${s.fs_top || ""} ${s.struct_classes || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  rows.sort((a, b) => {
    const k = state.sortKey;
    let va = a[k], vb = b[k];
    if (va === null || va === undefined) va = -1e9;
    if (vb === null || vb === undefined) vb = -1e9;
    if (typeof va === "number" && typeof vb === "number") {
      if (va !== vb) return state.sortAsc ? va - vb : vb - va;
      return a.start - b.start;
    }
    const cmp = String(va).localeCompare(String(vb));
    return state.sortAsc ? cmp : -cmp;
  });

  const totalMatches = rows.length;
  const cap = 1000;
  const displayRows = rows.slice(0, cap);
  document.getElementById("rowCount").textContent =
    totalMatches > cap ? `${cap} of ${totalMatches}` : String(totalMatches);

  const tbody = document.getElementById("sysBody");
  tbody.innerHTML = displayRows.map(s => `
    <tr class="sys-row ${s.id === state.selectedSystemId ? "active" : ""}" data-id="${s.id}">
      <td class="mono">${s.id}</td>
      <td>${isIslandDarkMatter(s) ? '<span class="badge b-idm">&#9671; IDM</span>' : (isFoldseekOnly(s) ? '<span class="badge b-fs">&#9660; FS</span>' : `<span class="badge b-${s.tier_idx}">${s.tier_idx > 0 ? "T" + s.tier_idx : "ORF"}</span>`)}</td>
      <td>${s.type}${s.subtype && s.subtype !== s.type ? " / " + s.subtype : ""}</td>
      <td class="mono">${s.contig}</td>
      <td class="mono">${fmtBp(s.start)}</td>
      <td class="mono">${fmtBp(s.end)}</td>
      <td class="mono">${s.n_genes}</td>
      <td>${s.tools}</td>
      <td class="mono">${fmtNum(s.max_gclr, 2)}</td>
      <td class="mono">${fmtNum(s.max_dp, 2)}</td>
      <td class="mono">${s.fs_top ? `${s.fs_top} (${fmtNum(s.fs_max_tm, 2)})` : (s.struct_classes && s.struct_classes.includes("Putative_Novel_Fold") ? "Novel_Fold" : (s.struct_classes && s.struct_classes.includes("Known_NotInDB") ? "Known_NotInDB" : "-"))}</td>
      <td class="mono">${s.gene_names || "-"}</td>
    </tr>
  `).join("");

  tbody.querySelectorAll("tr.sys-row").forEach(tr => {
    tr.addEventListener("click", () => {
      const sys = DATA.systems.find(x => x.id === tr.dataset.id);
      if (sys) jumpToSystem(sys);
    });
  });
}

function highlightActiveRow() {
  document.querySelectorAll("tr.sys-row").forEach(tr => {
    tr.classList.toggle("active", tr.dataset.id === state.selectedSystemId);
  });
}

initCanvases();
bindEvents();
refreshFullApp();
initServerMode();
</script>
</body>
</html>
"""


def _render_html_str(payload: dict) -> str:
    sample = str(payload.get("sample", "Genome"))
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return (
        HTML_TEMPLATE
        .replace("__SAMPLE__", sample)
        .replace("__PAYLOAD_JSON__", payload_json)
    )


def _render_html(payload: dict, out_path: Path) -> Path:
    html = _render_html_str(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def write_genome_browser_html(
    genes_df: pd.DataFrame,
    systems_df: pd.DataFrame,
    summary: dict,
    seq_lengths: dict[str, int],
    out_path: Path,
) -> Path:
    """Write a self-contained interactive genome track browser HTML with embedded DefenseHub results."""
    payload = _build_payload(genes_df, systems_df, summary, seq_lengths)
    return _render_html(payload, out_path)


def write_standalone_gff3_browser(out_path: Path) -> Path:
    """Write a standalone generic GFF3 + FASTA interactive track browser HTML."""
    return _render_html(_empty_payload(), out_path)
