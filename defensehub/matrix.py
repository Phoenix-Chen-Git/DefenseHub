"""Generate publication-grade Red/Blue Anti-Plasmid Defense Matrices (CSV + HTML + PNG/SVG).

Operates on any DefenseHub cohort directory produced by `defensehub batch` (containing
`<prefix>_system_matrix.tsv`, `<prefix>_strain_summary.tsv`, and optionally `<prefix>_manifest.tsv`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

COL_RED = "#CF3435"
COL_RED_MULTI = "#8C1515"
COL_BLUE = "#3B71CA"
COL_BLUE_MULTI = "#1E3A8A"
COL_ABSENT = "#F1F5F9"
COL_BG = "#FFFFFF"
COL_INK = "#0F172A"
COL_SUB = "#475569"
COL_MUTED = "#64748B"
COL_LINE = "#E2E8F0"

_FALLBACK_GENUS_PALETTE = [
    "#0F766E", "#0284C7", "#7C3AED", "#D97706", "#059669",
    "#DB2777", "#4F46E5", "#CA8A04", "#0891B2", "#64748B",
]

# Row definitions: (system_key, group_label, display_name, note, is_red)
ANTIPLASMID_ROW_SPECS: list[tuple[str, str, str, str, bool]] = [
    # Primary RM & DNA-modification barriers (RED)
    ("RM_Type_I",     "RM & Mod",       "RM Type I",           "HsdRMS · bipartite",    True),
    ("RM_Type_II",    "RM & Mod",       "RM Type II",          "PD-DExK / PLD / HATP",  True),
    ("RM_Type_IIG",   "RM & Mod",       "RM Type IIG",         "fused REase-MTase",     True),
    ("RM_Type_III",   "RM & Mod",       "RM Type III",         "Res-Mod · directional", True),
    ("BREX",          "RM & Mod",       "BREX (I / III / IV)", "phage & plasmid block", True),
    ("DISARM",        "RM & Mod",       "DISARM",              "broad restriction",     True),
    ("Dpd",           "RM & Mod",       "Dpd",                 "7-deazaG modification", True),
    ("SspBCDE",       "RM & Mod",       "SspBCDE",             "PT DNA modification",   True),
    ("Dnd",           "RM & Mod",       "Dnd",                 "PT DNA modification",   True),
    # Dedicated non-RM anti-plasmid barriers (RED)
    ("pAgo",          "Anti-Plasmid",   "pAgo",                "DNA-guided cleavage",   True),
    ("Lamassu-Fam",   "Anti-Plasmid",   "Lamassu (Cap4/Mrr)",  "DdmABC-like abortive",  True),
    ("Wadjet",        "Anti-Plasmid",   "Wadjet",              "JetABCD circular cut",  True),
    ("DdmDE",         "Anti-Plasmid",   "DdmDE",               "plasmid elimination",   True),
    ("ApsAB",         "Anti-Plasmid",   "ApsAB",               "anti-plasmid barrier",  True),
    ("Gao_Qat",       "Anti-Plasmid",   "QatABCD",             "plasmid restriction",   True),
    ("Shedu",         "Anti-Plasmid",   "Shedu",               "nuclease barrier",      True),
    ("Eleos",         "Anti-Plasmid",   "Eleos",               "anti-MGE barrier",      True),
    # Conditional / Modification-dependent / Spacer-dependent barriers (BLUE)
    ("McrBC",         "Type IV / Cond", "Type IV · McrBC",     "foreign m5C",           False),
    ("Other_Type_IV", "Type IV / Cond", "Type IV · Mrr/Other", "foreign mC / mA",       False),
    ("EcoKMcrA",      "Type IV / Cond", "Type IV · McrA",      "foreign m5C",           False),
    ("GmrSD",         "Type IV / Cond", "Type IV · GmrSD",     "ghmC / foreign",        False),
    ("PvuRts1I",      "Type IV / Cond", "Type IV · PvuRts1I",  "hmC / ghmC",            False),
    ("TgvAB",         "Type IV / Cond", "Type IV · TgvAB",     "mod-dependent",         False),
    ("Armada",        "Type IV / Cond", "Armada Type II",      "overlaps Type IIG",     False),
    ("Cas",           "Type IV / Cond", "CRISPR-Cas",          "spacer-dependent",      False),
]


def _infer_prefix(cohort_dir: Path, prefix: str | None) -> str:
    if prefix:
        return prefix
    cands = sorted(cohort_dir.glob("*_system_matrix.tsv"))
    if cands:
        return cands[0].name[: -len("_system_matrix.tsv")]
    raise FileNotFoundError(
        f"No *_system_matrix.tsv found in {cohort_dir}. Run `defensehub batch` first or pass --prefix."
    )


def _barrier_tier(n_red: int) -> tuple[int, str]:
    if n_red <= 0:
        return 0, "0_Red_Clean"
    if n_red == 1:
        return 1, "1_Red_SingleBarrier"
    if n_red <= 3:
        return 2, "2to3_Red_Moderate"
    return 3, "4plus_Red_High"


def _assign_genus_colors(genera: list[str]) -> dict[str, str]:
    known = {
        "Bacteroides": "#0F766E",
        "Phocaeicola": "#0284C7",
        "Parabacteroides": "#7C3AED",
        "Alistipes": "#D97706",
        "Paraprevotella": "#64748B",
        "Escherichia": "#DC2626",
    }
    colors: dict[str, str] = {}
    idx = 0
    for g in sorted(set(genera)):
        key = g or "Unknown"
        if key in known:
            colors[key] = known[key]
        else:
            colors[key] = _FALLBACK_GENUS_PALETTE[idx % len(_FALLBACK_GENUS_PALETTE)]
            idx += 1
    return colors


def generate_antiplasmid_matrix(
    cohort_dir: str | Path,
    *,
    prefix: str | None = None,
    outdir: str | Path | None = None,
    title: str | None = None,
    render_static: bool = True,
) -> dict:
    """Build anti-plasmid defense matrix CSV, interactive HTML, and optional PNG/SVG."""
    cdir = Path(cohort_dir).resolve()
    pref = _infer_prefix(cdir, prefix)
    out = Path(outdir).resolve() if outdir else cdir
    out.mkdir(parents=True, exist_ok=True)

    mat = pd.read_csv(cdir / f"{pref}_system_matrix.tsv", sep="\t")
    summ_path = cdir / f"{pref}_strain_summary.tsv"
    man_path = cdir / f"{pref}_manifest.tsv"

    for col in ("plate", "well", "species", "genus"):
        if col not in mat.columns:
            mat[col] = ""
        mat[col] = mat[col].fillna("").astype(str)

    if man_path.is_file():
        man = pd.read_csv(man_path, sep="\t", dtype=str).fillna("")
        extra_m = [c for c in ("source_plate", "source_well", "strain_id", "family") if c in man.columns and c not in mat.columns]
        if extra_m:
            mat = mat.merge(man[["sample_id"] + extra_m], on="sample_id", how="left")
    if summ_path.is_file():
        summ = pd.read_csv(summ_path, sep="\t")
        extra_s = [c for c in ("total_orfs", "df_systems", "tier2_novel_loci", "prostt5_only_genes") if c in summ.columns and c not in mat.columns]
        if extra_s:
            mat = mat.merge(summ[["sample_id"] + extra_s], on="sample_id", how="left")

    active_rows = [r for r in ANTIPLASMID_ROW_SPECS if r[0] in mat.columns and int(mat[r[0]].sum()) > 0]
    if not active_rows:
        # Fallback: still include core RM + Cas columns as zero so CSV/HTML remain valid
        active_rows = [ANTIPLASMID_ROW_SPECS[0], ANTIPLASMID_ROW_SPECS[1], ANTIPLASMID_ROW_SPECS[-1]]
        for r in active_rows:
            if r[0] not in mat.columns:
                mat[r[0]] = 0

    red_keys = [r[0] for r in active_rows if r[4]]
    blue_keys = [r[0] for r in active_rows if not r[4]]

    mat["n_red_loci"] = mat[red_keys].sum(axis=1).astype(int) if red_keys else 0
    mat["n_red_types"] = (mat[red_keys] > 0).sum(axis=1).astype(int) if red_keys else 0
    mat["n_blue_loci"] = mat[blue_keys].sum(axis=1).astype(int) if blue_keys else 0
    mat["n_total_ap_loci"] = mat["n_red_loci"] + mat["n_blue_loci"]
    mat["bucket"] = [ _barrier_tier(int(v))[0] for v in mat["n_red_loci"] ]
    mat["barrier_tier"] = [ _barrier_tier(int(v))[1] for v in mat["n_red_loci"] ]
    mat["red_barriers_list"] = mat.apply(
        lambda r: ";".join(f"{c}({int(r[c])})" for c in red_keys if int(r[c]) > 0), axis=1
    )
    mat["blue_barriers_list"] = mat.apply(
        lambda r: ";".join(f"{c}({int(r[c])})" for c in blue_keys if int(r[c]) > 0), axis=1
    )

    mat = mat.sort_values(
        by=["bucket", "n_red_loci", "n_blue_loci", "genus", "plate", "well", "sample_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    mat.insert(0, "matrix_rank", range(1, len(mat) + 1))

    # 1. Export Excel-friendly UTF-8-BOM CSV
    csv_cols = [c for c in (
        "matrix_rank", "barrier_tier", "plate", "well", "source_plate", "source_well",
        "sample_id", "strain_id", "species", "genus", "family", "total_orfs",
        "n_red_loci", "n_red_types", "n_blue_loci", "n_total_ap_loci",
        "red_barriers_list", "blue_barriers_list",
    ) if c in mat.columns] + red_keys + blue_keys + [
        c for c in ("df_systems", "tier2_novel_loci", "prostt5_only_genes") if c in mat.columns
    ]
    out_csv = out / f"{pref}_antiplasmid_matrix.csv"
    mat[csv_cols].to_csv(out_csv, index=False, encoding="utf-8-sig")

    genus_colors = _assign_genus_colors(mat["genus"].tolist())
    plot_title = title or f"Anti-Plasmid Defense Landscape — {pref} ({len(mat)} Strains)"

    # 2. Export Interactive Pure-White HTML Matrix Viewer
    out_html = out / f"{pref}_antiplasmid_matrix.html"
    rows_meta = [
        {"key": r[0], "group": r[1], "name": r[2], "note": r[3], "red": r[4],
         "n_strains": int((mat[r[0]] > 0).sum()), "n_loci": int(mat[r[0]].sum())}
        for r in active_rows
    ]
    strains_meta = [
        {
            "sid": str(r["sample_id"]),
            "plate": str(r.get("plate", "")),
            "well": str(r.get("well", "")),
            "species": str(r.get("species", "")) or str(r["sample_id"]),
            "genus": str(r.get("genus", "")) or "Unknown",
            "n_red": int(r["n_red_loci"]),
            "n_blue": int(r["n_blue_loci"]),
            "bucket": int(r["bucket"]),
            "vals": [int(r[spec[0]]) for spec in active_rows],
            "href": f"strains/{r['sample_id']}/integrated/defense_browser.html",
        }
        for _, r in mat.iterrows()
    ]
    payload = json.dumps({"rows": rows_meta, "strains": strains_meta, "genus_colors": genus_colors}, ensure_ascii=False)
    plates_uniq = sorted({s["plate"] for s in strains_meta if s["plate"]})
    plate_opts = "".join(f'<option value="{p}">{p}</option>' for p in plates_uniq)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{plot_title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #ffffff; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13px; }}
  header {{ padding: 14px 24px; border-bottom: 1px solid #e2e8f0; background: #ffffff; position: sticky; top: 0; z-index: 20; }}
  .top {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  h1 {{ margin: 0; font-size: 17px; font-weight: 700; }}
  .nav-btn {{ padding: 5px 11px; border: 1px solid #0f172a; border-radius: 6px; text-decoration: none; color: #0f172a; font-size: 12px; font-weight: 500; }}
  .nav-btn:hover {{ background: #0f172a; color: #ffffff; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }}
  input, select {{ height: 30px; padding: 0 9px; border: 1px solid #cbd5e1; border-radius: 5px; font-size: 12px; background: #ffffff; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #475569; margin-top: 8px; align-items: center; }}
  .sw {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: -1px; margin-right: 4px; }}
  main {{ padding: 14px 24px 36px; }}
  .wrap {{ overflow-x: auto; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px; background: #ffffff; }}
  canvas {{ display: block; cursor: pointer; }}
  #tt {{ position: fixed; display: none; pointer-events: none; z-index: 50; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; box-shadow: 0 8px 24px rgba(15,23,42,0.12); font-size: 12px; max-width: 320px; }}
  #tt .t1 {{ font-weight: 700; color: #0f172a; }}
  #tt .t2 {{ color: #475569; font-size: 11.5px; margin-top: 2px; }}
  .hint {{ color: #64748b; font-size: 12px; margin-left: auto; }}
</style>
</head>
<body>
<header>
  <div class="top">
    <h1>{plot_title}</h1>
    <div style="display:flex;gap:8px;">
      <a class="nav-btn" href="{pref}_antiplasmid_matrix.csv" download>Download CSV</a>
      <a class="nav-btn" href="{pref}_antiplasmid_matrix.png" target="_blank">High-Res PNG</a>
      <a class="nav-btn" href="index.html">&larr; Cohort Portal</a>
    </div>
  </div>
  <div class="controls">
    <input id="q" type="search" placeholder="Filter species, sample, plate/well..." style="width:220px">
    <select id="genus"><option value="">All Genera</option></select>
    <select id="plate"><option value="">All Plates</option>{plate_opts}</select>
    <select id="bucket">
      <option value="">All Barrier Tiers</option>
      <option value="0">0 Red Barriers (Cleanest)</option>
      <option value="1">1 Red Barrier (Single-Red)</option>
      <option value="2">2–3 Red Barriers</option>
      <option value="3">4+ Red Barriers</option>
    </select>
    <span class="hint" id="info"></span>
  </div>
  <div class="legend">
    <span><i class="sw" style="background:#CF3435"></i>Primary Barrier (1)</span>
    <span><i class="sw" style="background:#8C1515"></i>Primary Barrier (&ge;2)</span>
    <span><i class="sw" style="background:#3B71CA"></i>Type IV / Conditional (1)</span>
    <span><i class="sw" style="background:#1E3A8A"></i>Type IV / Conditional (&ge;2)</span>
    <span><i class="sw" style="background:#F1F5F9;border:1px solid #cbd5e1"></i>Absent</span>
  </div>
</header>
<main><div class="wrap"><canvas id="cv"></canvas></div></main>
<div id="tt"></div>
<script>
const D = {payload};
const gSel = document.getElementById('genus');
Object.keys(D.genus_colors).forEach(g => gSel.add(new Option(g, g)));
const pSel = document.getElementById('plate'), bSel = document.getElementById('bucket'), qEl = document.getElementById('q');
const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), tt = document.getElementById('tt');
let shown = D.strains;
const LEFT = 195, RIGHT = 92, TOP = 68, CELL_H = 22, BAR_H = 44;
let cellW = 8, W = 0, H = 0;

function draw() {{
  const q = qEl.value.trim().toLowerCase(), gn = gSel.value, pl = pSel.value, bk = bSel.value;
  shown = D.strains.filter(s => {{
    if (gn && s.genus !== gn) return false;
    if (pl && s.plate !== pl) return false;
    if (bk !== '' && String(s.bucket) !== bk) return false;
    if (q && !(`${{s.plate}} ${{s.well}} ${{s.species}} ${{s.sid}}`.toLowerCase().includes(q))) return false;
    return true;
  }});
  document.getElementById('info').textContent = `Showing ${{shown.length}} / ${{D.strains.length}} strains · Hover for details · Click column for Track Browser`;
  cellW = Math.max(6.5, Math.min(28, Math.floor((window.innerWidth - 360) / Math.max(shown.length, 1))));
  const nR = D.rows.length;
  W = LEFT + shown.length * cellW + RIGHT;
  H = TOP + BAR_H + 14 + nR * CELL_H + 24;
  const dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr;
  cv.style.width = W + 'px'; cv.style.height = H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, W, H);
  const maxTot = Math.max(1, ...shown.map(s => s.n_red + s.n_blue));
  const barBase = TOP + BAR_H;
  shown.forEach((s, ci) => {{
    const x = LEFT + ci * cellW;
    const hR = (s.n_red / maxTot) * BAR_H, hB = (s.n_blue / maxTot) * BAR_H;
    ctx.fillStyle = '#CF3435'; ctx.fillRect(x + 0.5, barBase - hR, Math.max(1.5, cellW - 1.2), hR);
    ctx.fillStyle = '#3B71CA'; ctx.fillRect(x + 0.5, barBase - hR - hB, Math.max(1.5, cellW - 1.2), hB);
    ctx.fillStyle = D.genus_colors[s.genus] || '#94a3b8'; ctx.fillRect(x + 0.5, barBase + 3, Math.max(1.5, cellW - 1.2), 7);
  }});
  ctx.fillStyle = '#475569'; ctx.font = '600 11px sans-serif'; ctx.textAlign = 'right';
  ctx.fillText('Barriers / strain', LEFT - 10, TOP + 22); ctx.fillText('Genus', LEFT - 10, barBase + 10);
  const matY = barBase + 14;
  D.rows.forEach((r, ri) => {{
    const y = matY + ri * CELL_H;
    ctx.fillStyle = r.red ? '#991b1b' : '#1e40af'; ctx.font = '600 11.5px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(r.name, LEFT - 10, y + 14.5);
    let hits = 0;
    shown.forEach((s, ci) => {{
      const v = s.vals[ri]; if (v > 0) hits++;
      const x = LEFT + ci * cellW;
      ctx.fillStyle = v <= 0 ? '#F1F5F9' : (r.red ? (v >= 2 ? '#8C1515' : '#CF3435') : (v >= 2 ? '#1E3A8A' : '#3B71CA'));
      ctx.fillRect(x + 0.6, y + 2, Math.max(1.5, cellW - 1.4), CELL_H - 4);
    }});
    ctx.fillStyle = '#334155'; ctx.font = '500 11px ui-monospace, monospace'; ctx.textAlign = 'left';
    const pct = shown.length ? Math.round(100 * hits / shown.length) : 0;
    ctx.fillText(`${{hits}} (${{pct}}%)`, LEFT + shown.length * cellW + 8, y + 14.5);
  }});
  const redCnt = D.rows.filter(r => r.red).length;
  if (redCnt > 0 && redCnt < D.rows.length) {{
    ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(LEFT - 180, matY + redCnt * CELL_H); ctx.lineTo(W - 8, matY + redCnt * CELL_H); ctx.stroke();
  }}
}}

function locate(ev) {{
  const rect = cv.getBoundingClientRect();
  const ci = Math.floor((ev.clientX - rect.left - LEFT) / cellW);
  const ri = Math.floor((ev.clientY - rect.top - (TOP + BAR_H + 14)) / CELL_H);
  if (ci < 0 || ci >= shown.length) return null;
  return {{ s: shown[ci], r: (ri >= 0 && ri < D.rows.length) ? D.rows[ri] : null, ri }};
}}
cv.addEventListener('mousemove', ev => {{
  const hit = locate(ev);
  if (!hit) {{ tt.style.display = 'none'; return; }}
  const s = hit.s;
  const vtxt = hit.r ? `<div class="t2"><strong>${{hit.r.name}}</strong> (${{hit.r.note}}): <strong>${{s.vals[hit.ri]}}</strong></div>` : '';
  tt.innerHTML = `<div class="t1">${{s.plate}} ${{s.well}} · ${{s.species}}</div><div class="t2">Primary (Red): <strong>${{s.n_red}}</strong> · Conditional (Blue): <strong>${{s.n_blue}}</strong></div>${{vtxt}}`;
  tt.style.display = 'block';
  tt.style.left = Math.min(window.innerWidth - 330, ev.clientX + 14) + 'px';
  tt.style.top = Math.min(window.innerHeight - 120, ev.clientY + 14) + 'px';
}});
cv.addEventListener('mouseleave', () => {{ tt.style.display = 'none'; }});
cv.addEventListener('click', ev => {{ const hit = locate(ev); if (hit) window.open(hit.s.href, '_blank', 'noopener'); }});
[qEl, gSel, pSel, bSel].forEach(el => {{ el.addEventListener('input', draw); el.addEventListener('change', draw); }});
window.addEventListener('resize', draw);
draw();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")

    # 3. Optional High-Res Static PNG + SVG (requires matplotlib)
    out_png: Path | None = None
    out_svg: Path | None = None
    if render_static:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.patches import Patch, Rectangle

            out_png = out / f"{pref}_antiplasmid_matrix.png"
            out_svg = out / f"{pref}_antiplasmid_matrix.svg"
            _render_static_figure(mat, active_rows, genus_colors, plot_title, out_png, out_svg)
        except ImportError:
            print("[matrix] matplotlib not installed; wrote CSV & interactive HTML (skipping PNG/SVG).", flush=True)

    return {
        "n_strains": len(mat),
        "n_systems": len(active_rows),
        "csv": str(out_csv),
        "html": str(out_html),
        "png": str(out_png) if out_png else None,
        "svg": str(out_svg) if out_svg else None,
    }


def _render_static_figure(
    mat: pd.DataFrame,
    active_rows: list[tuple[str, str, str, str, bool]],
    genus_colors: dict[str, str],
    title: str,
    out_png: Path,
    out_svg: Path,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    n_str = len(mat)
    n_rows = len(active_rows)
    b_counts = [int((mat["bucket"] == b).sum()) for b in range(4)]

    fig_w = max(13.0, min(23.0, 9.0 + n_str * 0.08))
    fig_h = max(7.2, min(12.2, 4.4 + n_rows * 0.37))
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=COL_BG)
    gs = fig.add_gridspec(
        nrows=3, ncols=2,
        height_ratios=[1.25, 0.32, max(4.0, n_rows * 0.34)],
        width_ratios=[14.5, 2.4],
        hspace=0.06, wspace=0.025,
        left=0.15, right=0.975, top=0.89, bottom=0.14,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_rib = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_mat = fig.add_subplot(gs[2, 0], sharex=ax_top)
    ax_right = fig.add_subplot(gs[2, 1], sharey=ax_mat)

    x = np.arange(n_str)
    cum = 0
    bucket_spans = []
    for b_idx, cnt in enumerate(b_counts):
        bucket_spans.append((b_idx, cum, cum + cnt))
        cum += cnt

    ax_top.set_facecolor(COL_BG)
    max_y = max(3, int(mat["n_total_ap_loci"].max()) + 2)
    if b_counts[0] > 0:
        ax_top.axvspan(-0.5, b_counts[0] - 0.5, color="#ECFDF5", alpha=0.85, zorder=0)
    if b_counts[1] > 0:
        ax_top.axvspan(b_counts[0] - 0.5, b_counts[0] + b_counts[1] - 0.5, color="#FEF3C7", alpha=0.7, zorder=0)
    ax_top.bar(x, mat["n_red_loci"], width=0.78, color=COL_RED, edgecolor="none", zorder=3)
    ax_top.bar(x, mat["n_blue_loci"], bottom=mat["n_red_loci"], width=0.78, color=COL_BLUE, edgecolor="none", zorder=3)
    ax_top.set_ylim(0, max_y + 1.5)
    ax_top.set_xlim(-0.7, n_str - 0.3)
    ax_top.set_ylabel("Loci / strain", fontsize=9.2, fontweight="bold", color=COL_INK)
    for sp in ("top", "right"):
        ax_top.spines[sp].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.yaxis.grid(True, color=COL_LINE, linewidth=0.6, linestyle="--", zorder=1)

    btitles = [
        (f"0 Red ({b_counts[0]})", "#065F46"),
        (f"1 Red ({b_counts[1]})", "#92400E"),
        (f"2–3 Red ({b_counts[2]})", "#334155"),
        (f"4+ Red ({b_counts[3]})", "#7F1D1D"),
    ]
    for b_idx, s_i, e_i in bucket_spans:
        if e_i <= s_i:
            continue
        ax_top.text((s_i + e_i - 1) / 2.0, max_y + 0.3, btitles[b_idx][0], ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color=btitles[b_idx][1])
        if b_idx > 0:
            ax_top.axvline(s_i - 0.5, color="#94A3B8", linewidth=1.0, linestyle="--", zorder=4)

    ax_rib.set_facecolor(COL_BG)
    ax_rib.set_ylim(0, 1)
    for i, r in mat.iterrows():
        gc = genus_colors.get(r["genus"] or "Unknown", "#94A3B8")
        ax_rib.add_patch(Rectangle((i - 0.45, 0.1), 0.9, 0.8, facecolor=gc, edgecolor="none"))
    ax_rib.set_yticks([0.5])
    ax_rib.set_yticklabels(["Genus"], fontsize=8.3, fontweight="bold", color=COL_SUB)
    ax_rib.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_rib.tick_params(axis="y", length=0, pad=5)
    for sp in ax_rib.spines.values():
        sp.set_visible(False)

    ax_mat.set_facecolor(COL_BG)
    red_end_idx = sum(1 for r in active_rows if r[4])
    for r_idx, (key, _grp, _dname, _note, is_red) in enumerate(active_rows):
        vals = mat[key].to_numpy(dtype=int)
        for c_idx, v in enumerate(vals):
            fc = COL_ABSENT if v <= 0 else (
                (COL_RED_MULTI if v >= 2 else COL_RED) if is_red else (COL_BLUE_MULTI if v >= 2 else COL_BLUE)
            )
            ax_mat.add_patch(Rectangle((c_idx - 0.44, r_idx - 0.40), 0.88, 0.80, facecolor=fc, edgecolor="none"))
    if 0 < red_end_idx < n_rows:
        ax_mat.axhline(red_end_idx - 0.5, color="#0F172A", linewidth=1.5, zorder=5)
    for b_idx, s_i, _ in bucket_spans[1:]:
        if s_i < n_str:
            ax_mat.axvline(s_i - 0.5, color="#94A3B8", linewidth=0.9, linestyle="--", zorder=4)

    ax_mat.set_ylim(n_rows - 0.5, -0.5)
    ax_mat.set_yticks(np.arange(n_rows))
    ax_mat.set_yticklabels([r[2] for r in active_rows], fontsize=9.0, fontweight="bold")
    for tick_lbl, spec in zip(ax_mat.get_yticklabels(), active_rows):
        tick_lbl.set_color("#991B1B" if spec[4] else "#1E40AF")
    ax_mat.tick_params(axis="y", length=0, pad=5)
    ax_mat.set_xlabel(f"{n_str} Strains ordered by Primary (Red) Barrier Load", fontsize=9.2, color=COL_SUB, labelpad=6)
    for sp in ("top", "right"):
        ax_mat.spines[sp].set_visible(False)

    ax_right.set_facecolor(COL_BG)
    prev_counts = [int((mat[r[0]] > 0).sum()) for r in active_rows]
    ax_right.barh(np.arange(n_rows), prev_counts, height=0.72,
                  color=[COL_RED if r[4] else COL_BLUE for r in active_rows], alpha=0.88)
    if 0 < red_end_idx < n_rows:
        ax_right.axhline(red_end_idx - 0.5, color="#0F172A", linewidth=1.5)
    ax_right.set_xlim(0, max(1, n_str) * 1.24)
    for r_idx, cnt in enumerate(prev_counts):
        ax_right.text(cnt + max(0.3, n_str * 0.015), r_idx, f"{cnt} ({100.0*cnt/max(1,n_str):.0f}%)",
                      va="center", ha="left", fontsize=8.0, color=COL_INK)
    ax_right.set_xlabel("Strains (%)", fontsize=8.8, fontweight="bold", color=COL_SUB)
    ax_right.tick_params(axis="y", left=False, labelleft=False)
    for sp in ("top", "right"):
        ax_right.spines[sp].set_visible(False)

    handles = [
        Patch(facecolor=COL_RED, label="Primary Barrier (1)"),
        Patch(facecolor=COL_RED_MULTI, label="Primary Barrier (≥2)"),
        Patch(facecolor=COL_BLUE, label="Type IV / Cond. (1)"),
        Patch(facecolor=COL_BLUE_MULTI, label="Type IV / Cond. (≥2)"),
        Patch(facecolor=COL_ABSENT, edgecolor="#CBD5E1", label="Absent"),
    ] + [Patch(facecolor=col, label=g) for g, col in list(genus_colors.items())[:7]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.015), ncol=6, frameon=False, fontsize=8.4)
    fig.suptitle(title, x=0.15, y=0.958, ha="left", fontsize=14.5, fontweight="bold", color=COL_INK)
    fig.savefig(out_png, dpi=220, facecolor=COL_BG)
    fig.savefig(out_svg, facecolor=COL_BG)
    plt.close(fig)
