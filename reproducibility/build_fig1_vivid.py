"""Generate an eye-catching, low-text, icon-rich Figure 1 for the ReBaT Bioinformatics manuscript.

Artwork attribution: Cell and molecular icons adapted from the Reactome Icon Library
(https://reactome.org/icon-lib, CC BY 4.0; cropped and composited into the pipeline diagram).
Color system adapted from Vivid-Illustration's curated academic palettes (blue-sky / ocean-breeze).
Canvas 1160x490 px ensures every text span (including sub/superscripts) renders >= 5.2 pt
when embedded at 0.96-0.98\\textwidth in Oxford Bioinformatics.
"""
from __future__ import annotations

import base64
import os
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
ICON_DIR = BASE_DIR / "figures" / "fig1_redesign" / "icons"
OUT_HTML = BASE_DIR / "figures" / "fig1_redesign" / "fig1.html"
OUT_PDF = BASE_DIR / "figures" / "fig1 rebat method and protocol.pdf"
OUT_PNG = BASE_DIR / "figures" / "fig1 rebat method and protocol.png"


def _find_browser() -> str | None:
    env_bin = os.environ.get("REBAT_CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for cand in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(cand)
        if found:
            return found
    for win_path in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(win_path).exists():
            return win_path
    return None


def img_uri(filename: str) -> str:
    raw = (ICON_DIR / filename).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_heatmap_cells(
    x0: float,
    y0: float,
    rows: int,
    cols: int,
    cw: float,
    ch: float,
    gap: float,
    pattern: list[list[str]],
    rx: float = 1.8,
) -> str:
    parts = []
    for r in range(rows):
        for c in range(cols):
            fill = pattern[r % len(pattern)][c % len(pattern[0])]
            x = x0 + c * (cw + gap)
            y = y0 + r * (ch + gap)
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
                f'rx="{rx}" fill="{fill}"/>'
            )
    return "\n".join(parts)


def make_html() -> str:
    c_purple = img_uri("cell_purple.png")
    c_teal = img_uri("cell_teal.png")
    c_amber = img_uri("cell_amber.png")
    c_target = img_uri("cell_target.png")
    c_pbmc = img_uri("cell_pbmc.png")
    c_dna = img_uri("dna_helix.png")
    c_mel = img_uri("cell_melanoma.png")

    hm_src = [
        ["#2563EB", "#93C5FD", "#F1F5F9", "#FCA5A5", "#DC2626", "#E2E8F0"],
        ["#60A5FA", "#F8FAFC", "#EF4444", "#B91C1C", "#CBD5E1", "#3B82F6"],
        ["#E2E8F0", "#1D4ED8", "#93C5FD", "#F8FAFC", "#F87171", "#991B1B"],
        ["#FCA5A5", "#DC2626", "#E2E8F0", "#2563EB", "#60A5FA", "#F1F5F9"],
    ]
    hm_out = [
        ["#1D4ED8", "#60A5FA", "#F1F5F9", "#FCA5A5", "#DC2626", "#E2E8F0", "#3B82F6"],
        ["#93C5FD", "#E2E8F0", "#EF4444", "#B91C1C", "#F8FAFC", "#60A5FA", "#F87171"],
        ["#F1F5F9", "#2563EB", "#93C5FD", "#F8FAFC", "#F87171", "#DC2626", "#CBD5E1"],
        ["#FCA5A5", "#DC2626", "#E2E8F0", "#1D4ED8", "#60A5FA", "#F1F5F9", "#EF4444"],
        ["#3B82F6", "#CBD5E1", "#FCA5A5", "#EF4444", "#E2E8F0", "#2563EB", "#93C5FD"],
    ]
    hm_z = [
        ["#7C3AED", "#C4B5FD", "#F3E8FF"],
        ["#A855F7", "#F5F3FF", "#6D28D9"],
        ["#DDD6FE", "#9333EA", "#C4B5FD"],
        ["#6D28D9", "#E9D5FF", "#A855F7"],
    ]
    hm_v = [
        ["#0284C7", "#7DD3FC", "#E0F2FE", "#F472B6", "#BE185D", "#BAE6FD"],
        ["#F9A8D4", "#0369A1", "#38BDF8", "#E0F2FE", "#EC4899", "#0284C7"],
        ["#BAE6FD", "#E0F2FE", "#BE185D", "#F472B6", "#38BDF8", "#0369A1"],
    ]

    src_hm_svg = build_heatmap_cells(0, 0, 4, 6, 9.2, 8.2, 1.5, hm_src, rx=1.6)
    out_hm_svg = build_heatmap_cells(0, 0, 5, 7, 12.2, 8.6, 1.6, hm_out, rx=1.8)
    z_hm_svg = build_heatmap_cells(0, 0, 4, 3, 9.2, 8.0, 1.5, hm_z, rx=1.6)
    v_hm_svg = build_heatmap_cells(0, 0, 3, 6, 8.8, 8.5, 1.5, hm_v, rx=1.6)

    # NOTE: Canvas is 1160 x 490 px -> 1 px CSS = 0.426 pt when embedded at 0.98\textwidth!
    # Every single font (including sub/sup!) is >= 12.2 px -> >= 5.20 pt printed!
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  @page {{
    size: 1160px 490px;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 1160px;
    height: 490px;
    background: #FFFFFF;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #0F172A;
    overflow: hidden;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  sub, sup {{
    font-size: 12.2px !important;
    line-height: 0;
  }}
  .canvas {{
    width: 1160px;
    height: 490px;
    padding: 8px 10px;
    display: flex;
    gap: 10px;
    background: #FFFFFF;
  }}

  .panel-a {{
    flex: 0 0 742px;
    display: flex;
    flex-direction: column;
    background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 100%);
    border: 1.5px solid #CBD5E1;
    border-radius: 13px;
    padding: 9px 10px 8px 10px;
  }}
  .panel-b {{
    flex: 1;
    display: flex;
    flex-direction: column;
    background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 100%);
    border: 1.5px solid #CBD5E1;
    border-radius: 13px;
    padding: 9px 10px 8px 10px;
  }}

  .p-header {{
    display: flex;
    align-items: center;
    gap: 7px;
    margin-bottom: 8px;
  }}
  .p-badge {{
    width: 24px;
    height: 24px;
    border-radius: 7px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    font-weight: 800;
    color: #FFFFFF;
    flex-shrink: 0;
  }}
  .p-badge-a {{ background: linear-gradient(135deg, #1D4ED8, #0D9488); }}
  .p-badge-b {{ background: linear-gradient(135deg, #DC2626, #EA580C); }}
  .p-title {{
    font-size: 17px;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.25px;
    white-space: nowrap;
  }}
  .p-sub {{
    margin-left: auto;
    font-size: 12.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .sub-a {{ background: #EFF6FF; color: #1D4ED8; border: 1px solid #93C5FD; }}
  .sub-b {{ background: #FEF2F2; color: #B91C1C; border: 1px solid #FCA5A5; }}

  .a-flow {{
    flex: 1;
    display: flex;
    align-items: stretch;
  }}

  .col {{ display: flex; flex-direction: column; justify-content: space-between; }}
  .col-inputs {{ width: 164px; gap: 7px; }}
  .col-stage1 {{ width: 170px; }}
  .col-stage2 {{ width: 170px; }}
  .col-stage3 {{ width: 172px; gap: 7px; }}

  .arrow-col {{
    width: 15px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}

  .card {{
    border-radius: 11px;
    padding: 7px 7px 6px 7px;
    display: flex;
    flex-direction: column;
    box-shadow: 0 2px 7px rgba(15, 23, 42, 0.05);
  }}
  .card-src {{ flex: 1.07; background: linear-gradient(160deg, #EFF6FF 0%, #FFFFFF 70%); border: 1.8px solid #3B82F6; }}
  .card-tgt {{ flex: 0.93; background: linear-gradient(160deg, #ECFDF5 0%, #FFFFFF 70%); border: 1.8px solid #0D9488; }}
  .card-s1  {{ flex: 1; background: linear-gradient(175deg, #FFFBEB 0%, #FFFFFF 65%); border: 1.8px solid #D97706; }}
  .card-s2  {{ flex: 1; background: linear-gradient(175deg, #EEF2FF 0%, #FFFFFF 65%); border: 1.8px solid #4F46E5; }}
  .card-s3  {{ flex: 1.05; background: linear-gradient(175deg, #FDF2F8 0%, #FFFFFF 68%); border: 1.8px solid #9333EA; }}
  .card-out {{
    flex: 0.95;
    background: linear-gradient(155deg, #0F172A 0%, #1E3A8A 100%);
    border: 1.8px solid #1D4ED8;
    color: #FFFFFF;
  }}

  .c-head {{
    display: flex;
    align-items: center;
    gap: 5px;
    margin-bottom: 4px;
  }}
  .step-num {{
    width: 20px;
    height: 20px;
    border-radius: 50%;
    color: #FFFFFF;
    font-size: 13.5px;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .num-s1 {{ background: #D97706; }}
  .num-s2 {{ background: #4F46E5; }}
  .num-s3 {{ background: #9333EA; }}

  .c-title {{
    font-size: 14px;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.2px;
    white-space: nowrap;
  }}
  .t-blue {{ color: #1D4ED8; }}
  .t-teal {{ color: #0F766E; }}
  .t-amber {{ color: #B45309; }}
  .t-indigo {{ color: #3730A3; }}
  .t-purple {{ color: #7E22CE; }}
  .t-white {{ color: #FFFFFF; }}

  .pill {{
    display: inline-block;
    font-size: 12.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    line-height: 1.2;
    white-space: nowrap;
  }}
  .pill-amber {{ background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }}
  .pill-indigo {{ background: #E0E7FF; color: #3730A3; border: 1px solid #A5B4FC; }}
  .pill-purple {{ background: #F3E8FF; color: #6B21A8; border: 1px solid #D8B4FE; }}
  .pill-teal {{ background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }}
  .pill-blue {{ background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }}
  .pill-dark {{ background: rgba(255,255,255,0.16); color: #F8FAFC; border: 1px solid rgba(255,255,255,0.34); }}

  .eq-box {{
    margin-top: auto;
    background: rgba(255,255,255,0.94);
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 4px 3px;
    text-align: center;
    font-size: 12.6px;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.28;
    white-space: nowrap;
  }}
  .eq-sub {{
    font-size: 12.3px;
    font-weight: 700;
    color: #334155;
  }}

  .vis-box {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 4px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }}

  .cell-cluster {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    margin: 2px 0 5px 0;
  }}
  .cell-cluster img {{
    height: 36px;
    width: auto;
    filter: drop-shadow(0 2px 3px rgba(15,23,42,0.16));
  }}

  .tgt-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 5px;
    margin: 2px 0;
  }}
  .tgt-cell-wrap {{
    position: relative;
    width: 54px;
    height: 54px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle, rgba(13,148,136,0.24) 0%, rgba(13,148,136,0) 72%);
    border-radius: 50%;
    flex-shrink: 0;
  }}
  .tgt-cell-wrap img {{
    width: 46px;
    height: 46px;
    object-fit: contain;
  }}
  .zero-badge {{
    position: absolute;
    top: -5px;
    right: -8px;
    background: #DC2626;
    color: #FFFFFF;
    font-size: 12.2px;
    font-weight: 800;
    padding: 0px 5px;
    border-radius: 999px;
    border: 1.5px solid #FFFFFF;
    white-space: nowrap;
  }}

  .out-pills {{
    display: flex;
    justify-content: space-between;
    gap: 4px;
    margin-top: 5px;
  }}
  .out-pill {{
    flex: 1;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.34);
    border-radius: 6px;
    padding: 3px 2px;
    text-align: center;
    font-size: 12.5px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.15;
    white-space: nowrap;
  }}
  .out-pill span {{
    display: block;
    font-size: 12.2px;
    font-weight: 600;
    color: #BFDBFE;
  }}

  .basal-rail {{
    height: 18px;
    margin-top: 4px;
    display: flex;
    align-items: center;
  }}

  /* Panel B */
  .b-stack {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 5px;
  }}
  .b-card-dev {{
    background: linear-gradient(135deg, #F1F5F9 0%, #FFFFFF 100%);
    border: 1.8px solid #64748B;
    border-radius: 10px;
    padding: 7px 9px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .icon-circle {{
    width: 36px;
    height: 36px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .ic-slate {{ background: #E2E8F0; border: 1.2px solid #94A3B8; }}
  .ic-fire {{ background: #DC2626; }}

  .firewall {{
    background: repeating-linear-gradient(-45deg, #FEF2F2, #FEF2F2 10px, #FFF7ED 10px, #FFF7ED 20px);
    border: 2px dashed #DC2626;
    border-radius: 10px;
    padding: 6px 9px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .fw-title {{
    font-size: 14px;
    font-weight: 900;
    color: #991B1B;
    white-space: nowrap;
  }}
  .fw-chips {{
    display: flex;
    gap: 4px;
    margin-top: 3px;
    flex-wrap: nowrap;
  }}
  .fw-chip {{
    font-size: 12.2px;
    font-weight: 800;
    color: #9A3412;
    background: #FFFFFF;
    border: 1px solid #FDBA74;
    border-radius: 5px;
    padding: 1px 5px;
    white-space: nowrap;
  }}

  .b-card-suite {{
    background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 55%);
    border: 1.8px solid #2563EB;
    border-radius: 10px;
    padding: 7px 8px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .atlas-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px;
  }}
  .atlas-tile {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 4px 5px;
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .atlas-icon {{
    width: 32px;
    height: 32px;
    border-radius: 7px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    padding: 2px;
  }}
  .atlas-icon img {{ max-width: 27px; max-height: 27px; object-fit: contain; }}
  .atlas-name {{ font-size: 13px; font-weight: 800; color: #0F172A; line-height: 1.1; white-space: nowrap; }}
  .atlas-meta {{ font-size: 12.2px; font-weight: 600; color: #475569; line-height: 1.1; margin-top: 1px; white-space: nowrap; }}
  .suite-foot {{
    background: #1E40AF;
    color: #FFFFFF;
    border-radius: 6px;
    padding: 3px 6px;
    font-size: 12.4px;
    font-weight: 800;
    text-align: center;
    white-space: nowrap;
  }}

  .b-card-out {{
    background: linear-gradient(180deg, #ECFDF5 0%, #FFFFFF 100%);
    border: 1.8px solid #059669;
    border-radius: 10px;
    padding: 7px 9px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .bar-track {{
    height: 24px;
    border-radius: 7px;
    overflow: hidden;
    display: flex;
    border: 1px solid #FFFFFF;
  }}
  .bar-fav {{ width: 69.1%; background: linear-gradient(90deg, #059669, #10B981); color: #FFFFFF; font-size: 13.5px; font-weight: 900; display: flex; align-items: center; justify-content: center; white-space: nowrap; }}
  .bar-ns  {{ width: 21.8%; background: #94A3B8; color: #FFFFFF; font-size: 12.8px; font-weight: 800; display: flex; align-items: center; justify-content: center; white-space: nowrap; }}
  .bar-adv {{ width: 9.1%;  background: linear-gradient(90deg, #E11D48, #F43F5E); color: #FFFFFF; font-size: 13px; font-weight: 900; display: flex; align-items: center; justify-content: center; }}
  .out-legend {{
    display: flex;
    justify-content: space-between;
    font-size: 12.5px;
    font-weight: 700;
    color: #334155;
    white-space: nowrap;
  }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 3px; vertical-align: -1px; }}
  .v-arrow {{ display: flex; justify-content: center; height: 10px; margin: -4px 0; z-index: 2; }}
</style>
</head>
<body>
<div class="canvas">

  <!-- ==================== PANEL A ==================== -->
  <div class="panel-a">
    <div class="p-header">
      <div class="p-badge p-badge-a">A</div>
      <div class="p-title">ReBaT: Reliability- &amp; Basal-Aware Transfer</div>
      <div class="p-sub sub-a">Simplified View · Eqs. 1–5</div>
    </div>

    <div class="a-flow">

      <!-- COL 1: INPUTS -->
      <div class="col col-inputs">
        <div class="card card-src">
          <div class="c-head"><div class="c-title t-blue">Source Atlases (S ≥ 2)</div></div>
          <div class="cell-cluster">
            <img src="{c_purple}" alt="Source cell 1" />
            <img src="{c_teal}" alt="Source cell 2" />
            <img src="{c_amber}" alt="Source cell 3" />
          </div>
          <div class="vis-box" style="padding:5px; gap:4px; flex:1;">
            <div style="display:flex; align-items:center; gap:6px; justify-content:center;">
              <svg width="74" height="46" viewBox="0 0 74 46">
                <rect x="6" y="0" width="66" height="39" rx="4" fill="#DBEAFE" stroke="#93C5FD" stroke-width="1"/>
                <rect x="3" y="3" width="66" height="39" rx="4" fill="#EFF6FF" stroke="#60A5FA" stroke-width="1"/>
                <g transform="translate(0, 6)">
                  <rect x="0" y="0" width="68" height="39" rx="4" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.3"/>
                  <g transform="translate(2.5, 2)">{src_hm_svg}</g>
                </g>
              </svg>
              <svg width="56" height="46" viewBox="0 0 56 46">
                <rect x="1" y="1" width="54" height="44" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
                <text x="28" y="15" text-anchor="middle" font-size="12.5" font-weight="800" fill="#1D4ED8">V<tspan font-size="12.2">blk/c</tspan></text>
                <line x1="12" y1="20" x2="12" y2="40" stroke="#94A3B8" stroke-width="2"/>
                <circle cx="12" cy="30" r="2.8" fill="#94A3B8"/>
                <line x1="28" y1="24" x2="28" y2="36" stroke="#3B82F6" stroke-width="2"/>
                <circle cx="28" cy="30" r="3.0" fill="#2563EB"/>
                <line x1="44" y1="27" x2="44" y2="33" stroke="#0D9488" stroke-width="2.2"/>
                <circle cx="44" cy="30" r="3.2" fill="#0D9488"/>
              </svg>
            </div>
            <div style="font-size:13px; font-weight:800; color:#1E40AF; white-space:nowrap;">Y<sup>(s)</sup> · Basal b<sup>(s)</sup></div>
          </div>
        </div>

        <div class="card card-tgt">
          <div class="c-head" style="margin-bottom:2px;"><div class="c-title t-teal">Unseen Target (t)</div></div>
          <div class="tgt-row">
            <div class="tgt-cell-wrap">
              <img src="{c_target}" alt="Unseen target cell" />
              <div class="zero-badge">0 pert</div>
            </div>
            <div class="vis-box" style="flex:1; padding:3px 4px;">
              <svg width="84" height="58" viewBox="0 0 84 58">
                <text x="42" y="13" text-anchor="middle" font-size="12.8" font-weight="800" fill="#0F766E">Basal b(t)</text>
                <line x1="6" y1="42" x2="78" y2="42" stroke="#94A3B8" stroke-width="1.3"/>
                <rect x="9" y="19" width="10" height="23" rx="2" fill="#0D9488"/>
                <rect x="22" y="25" width="10" height="17" rx="2" fill="#14B8A6"/>
                <rect x="35" y="38" width="10" height="4" rx="1.5" fill="#F43F5E"/>
                <rect x="48" y="21" width="10" height="21" rx="2" fill="#0D9488"/>
                <rect x="61" y="39" width="10" height="3" rx="1" fill="#F43F5E"/>
                <text x="42" y="55" text-anchor="middle" font-size="12.2" font-weight="800" fill="#BE123C">silenced≈0</text>
              </svg>
            </div>
          </div>
          <div style="text-align:center; margin-top:3px;"><span class="pill pill-teal">Untreated Basal Only</span></div>
        </div>
      </div>

      <!-- ARROW 1 -->
      <div class="arrow-col">
        <svg width="15" height="240" viewBox="0 0 15 240">
          <path d="M 0 54 L 6 54 L 6 120 L 11 120" fill="none" stroke="#3B82F6" stroke-width="2.5" stroke-linejoin="round"/>
          <path d="M 0 186 L 6 186 L 6 120" fill="none" stroke="#0D9488" stroke-width="2.5" stroke-linejoin="round"/>
          <polygon points="15,120 8,115 8,125" fill="#D97706"/>
        </svg>
      </div>

      <!-- COL 2: STAGE 1 -->
      <div class="col col-stage1">
        <div class="card card-s1">
          <div class="c-head">
            <div class="step-num num-s1">1</div>
            <div class="c-title t-amber">Basal Transport</div>
          </div>
          <div style="margin-bottom:5px; text-align:center;"><span class="pill pill-amber">Source-LOO (θ, δ)</span></div>
          <div class="vis-box" style="flex:1; padding:5px 4px;">
            <svg width="146" height="202" viewBox="0 0 146 202">
              <rect x="2" y="1" width="142" height="84" rx="7" fill="#FFFBEB" stroke="#FDE68A" stroke-width="1.2"/>
              <text x="73" y="16" text-anchor="middle" font-size="12.8" font-weight="800" fill="#92400E">Silenced (b<tspan font-size="12.2">t</tspan>≈0)</text>
              <line x1="10" y1="45" x2="136" y2="45" stroke="#64748B" stroke-width="1.4" stroke-dasharray="3,2"/>
              <rect x="14" y="45" width="28" height="31" rx="3" fill="#3B82F6"/>
              <text x="28" y="35" text-anchor="middle" font-size="12.4" font-weight="800" fill="#1D4ED8">Src</text>
              <text x="28" y="65" text-anchor="middle" font-size="12.8" font-weight="800" fill="#FFFFFF">−Δ</text>
              <path d="M 48 60 L 84 53" stroke="#D97706" stroke-width="2.6" fill="none" stroke-linecap="round"/>
              <polygon points="90,52 81,48 83,57" fill="#D97706"/>
              <text x="68" y="75" text-anchor="middle" font-size="12.2" font-weight="800" fill="#B45309">damp</text>
              <rect x="96" y="45" width="28" height="6" rx="2" fill="#0D9488"/>
              <text x="110" y="35" text-anchor="middle" font-size="12.4" font-weight="800" fill="#0F766E">Tgt</text>
              <text x="110" y="70" text-anchor="middle" font-size="12.6" font-weight="800" fill="#0F766E">≈0 ✓</text>

              <g transform="translate(0, 92)">
                <text x="73" y="12" text-anchor="middle" font-size="12.6" font-weight="800" fill="#1E293B">Count-Scale Map</text>
                <line x1="22" y1="90" x2="138" y2="90" stroke="#475569" stroke-width="1.5"/>
                <line x1="22" y1="90" x2="22" y2="20" stroke="#475569" stroke-width="1.5"/>
                <line x1="22" y1="85" x2="130" y2="26" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="4,3"/>
                <text x="80" y="34" font-size="12.2" font-weight="700" fill="#64748B">Linear</text>
                <path d="M 22 87 Q 56 85, 82 61 T 132 30" fill="none" stroke="#D97706" stroke-width="3" stroke-linecap="round"/>
                <circle cx="42" cy="83" r="3.5" fill="#DC2626"/>
                <circle cx="102" cy="45" r="3.5" fill="#0D9488"/>
                <text x="85" y="78" font-size="12.5" font-weight="800" fill="#B45309">ReBaT</text>
                <text x="80" y="106" text-anchor="middle" font-size="12.4" font-weight="700" fill="#475569">Target Basal b<tspan font-size="12.2">t</tspan></text>
                <text x="12" y="56" text-anchor="middle" font-size="12.4" font-weight="700" fill="#475569" transform="rotate(-90 12 56)">|R<tspan font-size="12.2">tr</tspan>|</text>
              </g>
            </svg>
          </div>
          <div class="eq-box" style="margin-top:5px;">
            R<sup>tr</sup>=(1−θ)R+θR<sup>mult</sup>
            <div class="eq-sub">V<sup>tr</sup>=max(V<sup>eff</sup>g²,10⁻⁸)</div>
          </div>
        </div>
      </div>

      <!-- ARROW 2 -->
      <div class="arrow-col">
        <svg width="15" height="60" viewBox="0 0 15 60">
          <line x1="0" y1="30" x2="9" y2="30" stroke="#4F46E5" stroke-width="2.6"/>
          <polygon points="15,30 8,25 8,35" fill="#4F46E5"/>
        </svg>
      </div>

      <!-- COL 3: STAGE 2 -->
      <div class="col col-stage2">
        <div class="card card-s2">
          <div class="c-head">
            <div class="step-num num-s2">2</div>
            <div class="c-title t-indigo">BGN Basis</div>
          </div>
          <div style="margin-bottom:5px; text-align:center;"><span class="pill pill-indigo">Precision + RMT</span></div>
          <div class="vis-box" style="flex:1; padding:5px 4px;">
            <svg width="146" height="202" viewBox="0 0 146 202">
              <rect x="2" y="1" width="142" height="62" rx="7" fill="#EEF2FF" stroke="#C7D2FE" stroke-width="1.2"/>
              <text x="73" y="16" text-anchor="middle" font-size="12.6" font-weight="800" fill="#3730A3">Consensus R<tspan font-size="12.2">init</tspan></text>
              <rect x="9" y="24" width="16" height="8" rx="2" fill="#94A3B8"/>
              <rect x="9" y="36" width="32" height="8" rx="2" fill="#6366F1"/>
              <rect x="9" y="48" width="24" height="8" rx="2" fill="#818CF8"/>
              <rect x="52" y="23" width="86" height="34" rx="6" fill="#FFFFFF" stroke="#A5B4FC" stroke-width="1.1"/>
              <text x="95" y="37" text-anchor="middle" font-size="12.2" font-weight="800" fill="#3730A3">1/(V<tspan font-size="12.2">tr</tspan>+τ²)</text>
              <text x="95" y="52" text-anchor="middle" font-size="12.4" font-weight="800" fill="#4F46E5">→ SVD</text>

              <line x1="73" y1="65" x2="73" y2="76" stroke="#4F46E5" stroke-width="2.2"/>
              <polygon points="73,82 68,74 78,74" fill="#4F46E5"/>

              <g transform="translate(0, 84)">
                <text x="73" y="12" text-anchor="middle" font-size="12.6" font-weight="800" fill="#1E293B">MP Bulk &amp; Spikes</text>
                <line x1="12" y1="96" x2="140" y2="96" stroke="#475569" stroke-width="1.5"/>
                <line x1="12" y1="96" x2="12" y2="20" stroke="#475569" stroke-width="1.5"/>
                <path d="M 16 96 C 21 42, 36 34, 54 52 C 66 64, 74 84, 78 96 Z" fill="#CBD5E1" fill-opacity="0.72" stroke="#64748B" stroke-width="1.6"/>
                <text x="45" y="82" text-anchor="middle" font-size="12.4" font-weight="800" fill="#475569">Noise</text>
                <line x1="80" y1="22" x2="80" y2="96" stroke="#DC2626" stroke-width="1.8" stroke-dasharray="4,2"/>
                <text x="80" y="112" text-anchor="middle" font-size="12.6" font-weight="800" fill="#DC2626">1 + √β</text>
                <text x="112" y="29" text-anchor="middle" font-size="12.4" font-weight="800" fill="#6D28D9">Signal w<tspan font-size="12.2">k</tspan></text>
                <line x1="97" y1="96" x2="97" y2="66" stroke="#6366F1" stroke-width="4" stroke-linecap="round"/>
                <circle cx="97" cy="64" r="3.8" fill="#4F46E5"/>
                <line x1="114" y1="96" x2="114" y2="51" stroke="#7C3AED" stroke-width="4" stroke-linecap="round"/>
                <circle cx="114" cy="49" r="4.0" fill="#7C3AED"/>
                <line x1="131" y1="96" x2="131" y2="38" stroke="#9333EA" stroke-width="4.4" stroke-linecap="round"/>
                <circle cx="131" cy="36" r="4.4" fill="#9333EA"/>
              </g>
            </svg>
          </div>
          <div class="eq-box" style="margin-top:5px;">
            w<sub>k</sub> = c<sub>L,k</sub>² c<sub>R,k</sub>²
            <div class="eq-sub">w<sub>k</sub> &gt; 10⁻⁴ → V<sub>r</sub></div>
          </div>
        </div>
      </div>

      <!-- ARROW 3 -->
      <div class="arrow-col">
        <svg width="15" height="200" viewBox="0 0 15 200">
          <line x1="0" y1="54" x2="9" y2="54" stroke="#9333EA" stroke-width="2.6"/>
          <polygon points="15,54 8,49 8,59" fill="#9333EA"/>
        </svg>
      </div>

      <!-- COL 4: STAGE 3 + OUTPUT -->
      <div class="col col-stage3">
        <div class="card card-s3">
          <div class="c-head" style="margin-bottom:4px;">
            <div class="step-num num-s3">3</div>
            <div class="c-title t-purple">Program EB</div>
          </div>
          <div class="vis-box" style="padding:5px; gap:5px; flex:1;">
            <div style="display:flex; align-items:center; justify-content:center; gap:5px;">
              <div style="text-align:center;">
                <svg width="36" height="42" viewBox="0 0 36 42">
                  <rect x="0.5" y="0.5" width="35" height="41" rx="4" fill="#FAF5FF" stroke="#9333EA" stroke-width="1.3"/>
                  <g transform="translate(2.5, 2)">{z_hm_svg}</g>
                </svg>
                <div style="font-size:13px; font-weight:800; color:#7E22CE;">Ẑ</div>
              </div>
              <div style="font-size:16px; font-weight:900; color:#64748B; margin-bottom:14px;">×</div>
              <div style="text-align:center;">
                <svg width="65" height="33" viewBox="0 0 65 33">
                  <rect x="0.5" y="0.5" width="64" height="32" rx="4" fill="#F0F9FF" stroke="#0284C7" stroke-width="1.3"/>
                  <g transform="translate(2, 2)">{v_hm_svg}</g>
                </svg>
                <div style="font-size:13px; font-weight:800; color:#0369A1;">V<sub>r</sub></div>
              </div>
            </div>
            <div style="display:flex; gap:4px; justify-content:center;">
              <span class="pill pill-purple" style="padding:1px 6px;">w<sub>prog</sub></span>
              <span class="pill pill-teal" style="padding:1px 6px;">≥ −b<sup>(t)</sup></span>
            </div>
          </div>
          <div class="eq-box" style="margin-top:5px;">
            Ẑ<sub>pk</sub> = λ<sub>pk</sub> Z̄<sub>pk</sub><sup>RE</sup>
            <div class="eq-sub">λ<sub>pk</sub>=w<sub>k</sub>σ̂²/(σ̂²+W)</div>
          </div>
        </div>

        <div class="v-arrow" style="margin:-7px 0;">
          <svg width="24" height="14" viewBox="0 0 24 14">
            <line x1="12" y1="0" x2="12" y2="8" stroke="#1D4ED8" stroke-width="2.6"/>
            <polygon points="12,14 6,6 18,6" fill="#1D4ED8"/>
          </svg>
        </div>

        <div class="card card-out">
          <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:4px;">
            <div class="c-title t-white">Predicted Ŷ</div>
            <span class="pill pill-dark" style="padding:1px 6px;">P × G</span>
          </div>
          <div style="background:rgba(255,255,255,0.96); border-radius:7px; padding:4px; display:flex; align-items:center; justify-content:center; gap:6px;">
            <svg width="100" height="53" viewBox="0 0 100 53">
              <g transform="translate(2, 2)">{out_hm_svg}</g>
            </svg>
            <svg width="36" height="53" viewBox="0 0 36 53">
              <defs>
                <linearGradient id="divGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#DC2626"/>
                  <stop offset="50%" stop-color="#F8FAFC"/>
                  <stop offset="100%" stop-color="#1D4ED8"/>
                </linearGradient>
              </defs>
              <rect x="2" y="4" width="10" height="44" rx="2" fill="url(#divGrad)" stroke="#CBD5E1" stroke-width="1"/>
              <text x="16" y="15" font-size="12.2" font-weight="800" fill="#B91C1C">+Δ</text>
              <text x="16" y="48" font-size="12.2" font-weight="800" fill="#1D4ED8">−Δ</text>
            </svg>
          </div>
          <div class="out-pills">
            <div class="out-pill">0.75 s<span>CPU</span></div>
            <div class="out-pill">0 MiB<span>GPU</span></div>
            <div class="out-pill">Zero<span>Train</span></div>
          </div>
        </div>
      </div>

    </div>

    <div class="basal-rail">
      <svg width="722" height="18" viewBox="0 0 722 18">
        <line x1="82" y1="1" x2="82" y2="10" stroke="#0D9488" stroke-width="2"/>
        <line x1="82" y1="10" x2="635" y2="10" stroke="#0D9488" stroke-width="2" stroke-dasharray="5,3"/>
        <line x1="264" y1="10" x2="264" y2="5" stroke="#0D9488" stroke-width="2"/>
        <polygon points="264,0 260,6 268,6" fill="#0D9488"/>
        <line x1="635" y1="10" x2="635" y2="5" stroke="#0D9488" stroke-width="2"/>
        <polygon points="635,0 631,6 639,6" fill="#0D9488"/>
        <rect x="292" y="1" width="320" height="16" rx="8" fill="#ECFDF5" stroke="#5EEAD4" stroke-width="1"/>
        <text x="452" y="13" text-anchor="middle" font-size="12.2" font-weight="800" fill="#0F766E">Target basal b(t) → Stage 1 &amp; Stage 3 compat./floor</text>
      </svg>
    </div>
  </div>

  <!-- ==================== PANEL B ==================== -->
  <div class="panel-b">
    <div class="p-header">
      <div class="p-badge p-badge-b">B</div>
      <div class="p-title">Zero-Leakage Protocol</div>
      <div class="p-sub sub-b">SAP v1.10</div>
    </div>

    <div class="b-stack">

      <div class="b-card-dev">
        <div class="icon-circle ic-slate">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2.2" stroke-linecap="round">
            <circle cx="6" cy="6" r="2.5" fill="#3B82F6" stroke="#1E40AF"/>
            <circle cx="18" cy="6" r="2.5" fill="#0D9488" stroke="#0F766E"/>
            <circle cx="6" cy="18" r="2.5" fill="#64748B" stroke="#1E293B"/>
            <path d="M6 8.5v7"/><path d="M18 8.5c0 4-3 5-12 5"/>
          </svg>
        </div>
        <div style="flex:1;">
          <div style="font-size:13.8px; font-weight:800; color:#0F172A; white-space:nowrap;">1. Dev Discovery (Replogle 80%)</div>
          <div style="font-size:12.4px; font-weight:600; color:#475569; margin-top:1px; white-space:nowrap;">K562 · RPE1 · HepG2 → Frozen</div>
          <div style="margin-top:3px;"><span class="pill pill-blue" style="padding:1px 7px;">❄ rebat-v1.1 · SHA 028707b8</span></div>
        </div>
      </div>

      <div class="v-arrow">
        <svg width="22" height="10" viewBox="0 0 22 10">
          <line x1="11" y1="0" x2="11" y2="5" stroke="#DC2626" stroke-width="2.5"/>
          <polygon points="11,10 6,4 16,4" fill="#DC2626"/>
        </svg>
      </div>

      <div class="firewall">
        <div class="icon-circle ic-fire">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
            <path d="M12 2L4 5.5v6c0 5.2 3.4 9.7 8 11 4.6-1.3 8-5.8 8-11v-6L12 2z" fill="#FFFFFF" fill-opacity="0.2" stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>
            <rect x="8.5" y="11" width="7" height="5.5" rx="1.4" fill="#FFFFFF"/>
            <path d="M10 11V9a2 2 0 1 1 4 0v2" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>
          </svg>
        </div>
        <div style="flex:1;">
          <div class="fw-title">HARD LANDLOCK FIREWALL</div>
          <div class="fw-chips">
            <span class="fw-chip">ABI v4 (0x7fff)</span>
            <span class="fw-chip">780 Workers</span>
            <span class="fw-chip">0 Opens</span>
          </div>
        </div>
      </div>

      <div class="v-arrow">
        <svg width="22" height="10" viewBox="0 0 22 10">
          <line x1="11" y1="0" x2="11" y2="5" stroke="#2563EB" stroke-width="2.5"/>
          <polygon points="11,10 6,4 16,4" fill="#2563EB"/>
        </svg>
      </div>

      <div class="b-card-suite">
        <div style="display:flex; align-items:center; justify-content:space-between;">
          <div style="font-size:13.8px; font-weight:800; color:#1E40AF; white-space:nowrap;">2. Single-Shot 4-Atlas Suite</div>
          <span class="pill pill-blue" style="padding:1px 6px;">0444 Lock</span>
        </div>

        <div class="atlas-grid">
          <div class="atlas-tile">
            <div class="atlas-icon"><img src="{c_dna}" alt="DNA helix" /></div>
            <div>
              <div class="atlas-name">Replogle–Nadig</div>
              <div class="atlas-meta">Jurkat · Tier 1</div>
            </div>
          </div>
          <div class="atlas-tile">
            <div class="atlas-icon">
              <svg width="28" height="28" viewBox="0 0 40 40">
                <defs>
                  <linearGradient id="pillTop" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#F97316"/><stop offset="100%" stop-color="#DC2626"/>
                  </linearGradient>
                  <linearGradient id="pillBot" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#38BDF8"/><stop offset="100%" stop-color="#2563EB"/>
                  </linearGradient>
                </defs>
                <polygon points="29,6 35,9.5 35,16.5 29,20 23,16.5 23,9.5" fill="none" stroke="#94A3B8" stroke-width="1.8"/>
                <g transform="rotate(-38 19 22)">
                  <rect x="6" y="15" width="14" height="13" rx="6.5" fill="url(#pillTop)"/>
                  <rect x="14" y="15" width="18" height="13" rx="6.5" fill="url(#pillBot)"/>
                  <rect x="13" y="15" width="6" height="13" fill="url(#pillTop)"/>
                  <line x1="19" y1="15" x2="19" y2="28" stroke="#FFFFFF" stroke-width="1.2"/>
                </g>
              </svg>
            </div>
            <div>
              <div class="atlas-name">SciPlex3</div>
              <div class="atlas-meta">Drugs · Tier 2</div>
            </div>
          </div>
          <div class="atlas-tile">
            <div class="atlas-icon"><img src="{c_pbmc}" alt="PBMC immune cell" /></div>
            <div>
              <div class="atlas-name">OP3 PBMCs</div>
              <div class="atlas-meta">4 Cells · Tier 2</div>
            </div>
          </div>
          <div class="atlas-tile">
            <div class="atlas-icon"><img src="{c_mel}" alt="Melanoma cell" /></div>
            <div>
              <div class="atlas-name">Frangieh21</div>
              <div class="atlas-meta">Cas9 · Tier 3</div>
            </div>
          </div>
        </div>

        <div class="suite-foot">48 Locked Folds · 34 Arms (15 Primary + 19 Ctrl)</div>
      </div>

      <div class="v-arrow">
        <svg width="22" height="10" viewBox="0 0 22 10">
          <line x1="11" y1="0" x2="11" y2="5" stroke="#059669" stroke-width="2.5"/>
          <polygon points="11,10 6,4 16,4" fill="#059669"/>
        </svg>
      </div>

      <div class="b-card-out">
        <div style="display:flex; align-items:center; justify-content:space-between;">
          <div style="font-size:13.8px; font-weight:800; color:#065F46; white-space:nowrap;">3. Confirmatory Inference</div>
          <span class="pill pill-teal" style="padding:1px 6px;">55 Holm Tests</span>
        </div>

        <div class="bar-track">
          <div class="bar-fav">38 Favorable</div>
          <div class="bar-ns">12 NS</div>
          <div class="bar-adv">5</div>
        </div>

        <div class="out-legend">
          <span><i class="dot" style="background:#059669;"></i>38 Fav (69%)</span>
          <span><i class="dot" style="background:#94A3B8;"></i>12 NS (22%)</span>
          <span><i class="dot" style="background:#E11D48;"></i>5 Adv (9%)</span>
        </div>
      </div>

    </div>
  </div>

</div>
</body>
</html>
"""


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html = make_html()
    OUT_HTML.write_text(html, encoding="utf-8")

    chrome_bin = _find_browser()
    launch_kwargs = {"headless": True}
    if chrome_bin:
        launch_kwargs["executable_path"] = chrome_bin

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1160, "height": 490},
            device_scale_factor=3,
        )
        page = context.new_page()
        page.goto(OUT_HTML.as_uri(), wait_until="networkidle")
        page.screenshot(path=str(OUT_PNG), full_page=False)
        page.pdf(
            path=str(OUT_PDF),
            width="1160px",
            height="490px",
            print_background=True,
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            page_ranges="1",
        )
        browser.close()

    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
