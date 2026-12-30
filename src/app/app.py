"""
PlastiDetect — Streamlit Dashboard (Refined UI)
================================================
Clean scientific aesthetic — off-white, ocean teal, warm amber.
"""

import sys
import io
import csv
from pathlib import Path
from datetime import datetime

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils.counter import (
    count_from_yolo_result,
    CLASS_NAMES,
    CLASS_COLORS_HEX,
)

# ── Refined class colours (muted, scientific) ──────────────
CLASS_COLORS_HEX = {
    "fiber":    "#e07b54",   # warm terracotta
    "bead":     "#5eafc6",   # ocean blue
    "fragment": "#a78bca",   # soft violet
    "debris":   "#e5a94b",   # warm amber
    "film":     "#6ab187",   # sage green
}

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="PlastiDetect",
    page_icon="assets/icon.png" if (PROJECT_ROOT / "assets/icon.png").exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ────────────────────────────────────────────
BG          = "#0d1117"
SURFACE     = "#161b22"
SURFACE2    = "#1c2128"
BORDER      = "#30363d"
ACCENT      = "#5eafc6"        # ocean teal-blue
ACCENT_DIM  = "rgba(94,175,198,0.12)"
TXT_PRIMARY = "#e6edf3"
TXT_MUTED   = "#7d8590"
TXT_FAINT   = "#484f58"
SUCCESS     = "#3fb950"
WARNING     = "#d29922"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

/* ── Reset & base ─────────────────────────── */
html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {TXT_PRIMARY};
}}
.stApp {{
    background-color: {BG};
}}

/* ── Hide streamlit chrome ─────────────────── */
#MainMenu, footer, header {{ visibility: hidden; }}
.stDeployButton {{ display: none; }}

/* ── Sidebar ───────────────────────────────── */
[data-testid="stSidebar"] {{
    background-color: {SURFACE} !important;
    border-right: 1px solid {BORDER} !important;
}}
[data-testid="stSidebar"] * {{
    color: {TXT_PRIMARY} !important;
}}

/* ── Sidebar wordmark ──────────────────────── */
.wordmark {{
    padding: 1.4rem 0 1rem 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 1.4rem;
}}
.wordmark-title {{
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: {TXT_PRIMARY};
}}
.wordmark-sub {{
    font-size: 0.72rem;
    color: {TXT_MUTED};
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 2px;
}}

/* ── Sidebar pill labels ───────────────────── */
.pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 0.02em;
}}
.pill-ok  {{ background: rgba(63,185,80,0.12); color:{SUCCESS}; border:1px solid rgba(63,185,80,0.25); }}
.pill-warn{{ background: rgba(210,153,34,0.12); color:{WARNING}; border:1px solid rgba(210,153,34,0.25); }}

/* ── Sidebar label headings ────────────────── */
.sb-label {{
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {TXT_MUTED};
    margin: 1.2rem 0 0.5rem 0;
}}

/* ── Class dot row ─────────────────────────── */
.cls-row {{
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 4px 0;
    font-size: 0.83rem;
    color: {TXT_PRIMARY};
}}
.cls-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}}
.cls-desc {{
    color: {TXT_MUTED};
    font-size: 0.77rem;
}}

/* ── Page header ───────────────────────────── */
.page-header {{
    padding: 2rem 0 1.6rem 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 1.8rem;
}}
.page-title {{
    font-size: 1.55rem;
    font-weight: 600;
    color: {TXT_PRIMARY};
    letter-spacing: -0.01em;
    line-height: 1.2;
}}
.page-sub {{
    font-size: 0.88rem;
    color: {TXT_MUTED};
    margin-top: 4px;
}}

/* ── Tabs ──────────────────────────────────── */
button[data-baseweb="tab"] {{
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    color: {TXT_MUTED} !important;
    padding: 0.5rem 1rem !important;
    border-radius: 0 !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {TXT_PRIMARY} !important;
    border-bottom: 2px solid {ACCENT} !important;
}}
/* Override Streamlit's default red/orange tab indicator */
[data-baseweb="tab-highlight"] {{
    background-color: {ACCENT} !important;
}}
[data-baseweb="tab-border"] {{
    background-color: {BORDER} !important;
}}
[data-testid="stTabsContent"] {{
    padding-top: 1.2rem !important;
}}

/* ── Section label ─────────────────────────── */
.sec {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: {TXT_MUTED};
    margin: 0 0 0.9rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {BORDER};
}}

/* ── Stat cards ────────────────────────────── */
.stat-grid {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 10px;
    margin: 1.4rem 0;
}}
.stat-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 1rem 0.8rem;
    text-align: center;
}}
.stat-val {{
    font-size: 1.7rem;
    font-weight: 600;
    line-height: 1;
    font-variant-numeric: tabular-nums;
}}
.stat-lbl {{
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: {TXT_MUTED};
    margin-top: 5px;
}}

/* ── Info panel ────────────────────────────── */
.info-panel {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 6px;
    padding: 1.1rem 1.3rem;
    font-size: 0.86rem;
    color: {TXT_MUTED};
    line-height: 1.6;
}}
.info-panel b {{ color: {TXT_PRIMARY}; }}

/* ── Upload zone ───────────────────────────── */
[data-testid="stFileUploader"] {{
    background: {SURFACE} !important;
    border: 1px dashed {BORDER} !important;
    border-radius: 8px !important;
}}
[data-testid="stFileUploader"]:hover {{
    border-color: {ACCENT} !important;
}}
/* Force dark background on inner uploader drop area */
[data-testid="stFileUploaderDropzone"] {{
    background-color: {SURFACE} !important;
    border: none !important;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
    background-color: {SURFACE2} !important;
}}
/* File uploader label text */
[data-testid="stFileUploaderDropzoneInstructions"] span {{
    color: {TXT_MUTED} !important;
}}
/* Uploaded file entry (the row showing filename) */
[data-testid="stFileUploaderFile"] {{
    background-color: {SURFACE2} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
}}

/* ── Buttons ───────────────────────────────── */
.stButton > button {{
    background: {ACCENT} !important;
    color: {BG} !important;
    border: none !important;
    border-radius: 6px !important;
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 1.3rem !important;
    letter-spacing: 0.02em !important;
}}
.stButton > button:hover {{
    opacity: 0.88 !important;
}}

/* Download buttons */
[data-testid="stDownloadButton"] > button {{
    background: {SURFACE} !important;
    color: {TXT_PRIMARY} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}}
[data-testid="stDownloadButton"] > button:hover {{
    border-color: {ACCENT} !important;
    color: {ACCENT} !important;
}}

/* ── Sliders ───────────────────────────────── */
/* Track fill (the active/filled portion) */
[data-testid="stSlider"] [class*="track"] > div:first-child {{
    background: {ACCENT} !important;
}}
/* Thumb handle */
[data-testid="stSlider"] [class*="thumb"] {{
    background: {ACCENT} !important;
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 2px {BG}, 0 0 0 4px {ACCENT} !important;
}}
/* Track background */
[data-testid="stSlider"] [class*="track"] {{
    background: {BORDER} !important;
}}
/* Value label */
[data-testid="stSlider"] [class*="tickValue"] {{
    color: {TXT_MUTED} !important;
}}

/* ── Metric widgets ────────────────────────── */
[data-testid="metric-container"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 0.8rem 1rem;
}}

/* ── Scrollbar ─────────────────────────────── */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {BG}; }}
::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 4px; }}
::-webkit-scrollbar-thumb:hover {{ background: {TXT_FAINT}; }}

/* ── Monospace code ────────────────────────── */
code {{
    font-family: 'IBM Plex Mono', monospace;
    background: {SURFACE2};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 1px 5px;
    font-size: 0.82em;
    color: {ACCENT};
}}
pre code {{
    display: block;
    padding: 0.8rem 1rem;
    border-radius: 6px;
    overflow-x: auto;
}}

/* ── Dataframe ─────────────────────────────── */
[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
    overflow: hidden;
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ── Plotly theme ─────────────────────────────────────────────
PLOTLY = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TXT_PRIMARY, family="Inter", size=12),
    margin=dict(l=10, r=10, t=36, b=10),
)
GRID = dict(gridcolor=BORDER, zerolinecolor=BORDER)


# ── Helpers ──────────────────────────────────────────────────
# ── Patch for Ultralytics 8.4.x fuse() bug ─────────────────────────────────
# Ultralytics ≥8.4 calls delattr(m, 'bn') inside fuse() without first checking
# hasattr. When a model was trained with an older version that already fused BN
# this raises: AttributeError: 'Conv' object has no attribute 'bn'.
# We permanently replace nn.Module.__delattr__ with a version that silently
# skips missing attributes — this is safe because the only consequence of
# skipping a missing 'bn' deletion is that fuse() is a no-op for that layer.
import torch.nn as _nn
_orig_nn_delattr = _nn.Module.__delattr__

def _safe_nn_delattr(self, name):
    try:
        _orig_nn_delattr(self, name)
    except AttributeError:
        pass  # already removed — harmless

_nn.Module.__delattr__ = _safe_nn_delattr
# ─────────────────────────────────────────────────────────────────────────────


@st.cache_resource
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


def find_weights() -> list[Path]:
    found = []
    for d in [PROJECT_ROOT / "runs", PROJECT_ROOT / "weights"]:
        if d.exists():
            found.extend(d.rglob("best.pt"))
            found.extend(d.rglob("last.pt"))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def infer(model, img: Image.Image, conf: float, iou: float):
    return model.predict(np.array(img), conf=conf, iou=iou, verbose=False)[0]



def annotate(result, img: Image.Image) -> Image.Image:
    arr = result.plot(conf=True, labels=True, line_width=2, font_size=0.55)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def donut(counts: dict) -> go.Figure:
    labels = [k for k, v in counts.items() if k != "total" and v > 0]
    values = [v for k, v in counts.items() if k != "total" and v > 0]
    colors = [CLASS_COLORS_HEX.get(k, TXT_MUTED) for k in labels]
    total  = sum(values)
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.62,
        marker=dict(colors=colors, line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(size=12),
        hovertemplate="<b>%{label}</b><br>%{value} particles<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY, showlegend=False,
        annotations=[dict(
            text=f"<b>{total}</b><br><span style='font-size:11px;color:{TXT_MUTED}'>total</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=22, color=TXT_PRIMARY),
        )],
    )
    return fig


def bar(counts: dict) -> go.Figure:
    classes = [k for k in CLASS_NAMES if k in counts]
    values  = [counts.get(k, 0) for k in classes]
    colors  = [CLASS_COLORS_HEX.get(k, TXT_MUTED) for k in classes]
    fig = go.Figure(go.Bar(
        x=classes, y=values,
        marker=dict(color=colors, opacity=0.85),
        text=values, textposition="outside",
        textfont=dict(size=13, color=TXT_PRIMARY),
        hovertemplate="<b>%{x}</b>: %{y}<extra></extra>",
    ))
    fig.update_layout(**PLOTLY, bargap=0.4,
        xaxis=dict(**GRID, showgrid=False),
        yaxis=dict(**GRID),
    )
    return fig


def stacked_bar(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for cls in CLASS_NAMES:
        if cls in df.columns:
            fig.add_trace(go.Bar(
                name=cls, x=df["image"], y=df[cls],
                marker_color=CLASS_COLORS_HEX.get(cls, TXT_MUTED),
                marker_opacity=0.85,
                hovertemplate=f"<b>{cls}</b>: %{{y}}<extra></extra>",
            ))
    fig.update_layout(
        **PLOTLY, barmode="stack",
        xaxis=dict(**GRID, tickangle=-40),
        yaxis=dict(**GRID, title="Count"),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    )
    return fig


def to_csv_str(rows: list[dict]) -> str:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    return buf.getvalue()


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div class="wordmark">
        <div class="wordmark-title">PlastiDetect</div>
        <div class="wordmark-sub">Microplastic Detection System</div>
    </div>
    """, unsafe_allow_html=True)

    # Model
    st.markdown('<div class="sb-label">Model weights</div>', unsafe_allow_html=True)
    weights_list = find_weights()
    if weights_list:
        labels = [str(w.relative_to(PROJECT_ROOT)) for w in weights_list]
        sel_label = st.selectbox("weights", labels, index=0, label_visibility="collapsed")
        sel_weights = weights_list[labels.index(sel_label)]
        st.markdown('<span class="pill pill-ok">Model ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-warn">No model found</span>', unsafe_allow_html=True)
        sel_weights = None

    # Detection params
    st.markdown('<div class="sb-label">Detection</div>', unsafe_allow_html=True)
    conf_thresh = st.slider("Confidence", 0.10, 0.95, 0.30, 0.05)
    iou_thresh  = st.slider("IoU (NMS)",  0.10, 0.95, 0.45, 0.05)

    # Class legend
    st.markdown('<div class="sb-label">Particle classes</div>', unsafe_allow_html=True)
    class_meta = {
        "fiber":    "Long, thread-like",
        "bead":     "Spherical / round",
        "fragment": "Irregular pieces",
        "debris":   "Mixed clusters",
        "film":     "Thin flat plastic",
    }
    for cls, desc in class_meta.items():
        color = CLASS_COLORS_HEX[cls]
        st.markdown(
            f'<div class="cls-row">'
            f'<div class="cls-dot" style="background:{color}"></div>'
            f'<span><b>{cls}</b> <span class="cls-desc">— {desc}</span></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("About"):
        st.markdown(f"""
        <span style='color:{TXT_MUTED};font-size:0.83rem;line-height:1.6'>
        YOLOv8s fine-tuned on the Micro Plastic Dataset (Kaggle).
        Detects fibers, beads, fragments, debris, and films in
        microscope images of water samples.<br><br>
        mAP50 <b style='color:{TXT_PRIMARY}'>0.769</b> &nbsp;·&nbsp;
        124 epochs &nbsp;·&nbsp; RTX 3050
        </span>
        """, unsafe_allow_html=True)


# ── Page header ──────────────────────────────────────────────
st.markdown(f"""
<div class="page-header">
    <div class="page-title">Microplastic Detection</div>
    <div class="page-sub">YOLOv8 — automated particle detection &amp; classification in water samples</div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────
tab_detect, tab_batch, tab_metrics, tab_about = st.tabs([
    "Detection Lab", "Batch Analysis", "Model Metrics", "About",
])


# ═══════════════════════════════════════════════════════════════
# TAB 1 — DETECTION LAB
# ═══════════════════════════════════════════════════════════════
with tab_detect:
    uploaded = st.file_uploader(
        "Upload a microscope image",
        type=["jpg", "jpeg", "png", "tiff", "tif"],
        key="single_upload",
    )

    if not uploaded:
        st.markdown(f"""
        <div class="info-panel">
            <b>How to use</b><br>
            Upload a microscope image of a water sample above. PlastiDetect will detect
            and classify microplastic particles — fibers, beads, fragments, debris and films —
            and return an annotated image with per-class particle counts.
        </div>
        """, unsafe_allow_html=True)
    else:
        pil_img = Image.open(uploaded).convert("RGB")
        w, h = pil_img.size

        col_src, col_out = st.columns(2, gap="large")
        with col_src:
            st.markdown('<div class="sec">Source image</div>', unsafe_allow_html=True)
            st.image(pil_img, use_container_width=True,
                     caption=f"{uploaded.name}  ·  {w} × {h} px")

        with col_out:
            st.markdown('<div class="sec">Detection result</div>', unsafe_allow_html=True)
            if sel_weights is None:
                st.warning("No model loaded. Run training first.")
            else:
                with st.spinner("Running detection…"):
                    model  = load_model(str(sel_weights))
                    result = infer(model, pil_img, conf_thresh, iou_thresh)
                    ann    = annotate(result, pil_img)
                    counts = count_from_yolo_result(result, uploaded.name)
                st.image(ann, use_container_width=True,
                         caption=f"{counts.total} particle(s) detected")

        # ── Counts ───────────────────────────────────────
        if sel_weights:
            counts_dict = {k: getattr(counts, k, 0) for k in CLASS_NAMES}
            counts_dict["total"] = counts.total

            metric_rows = [
                ("Total",     counts.total,    TXT_PRIMARY),
                ("Fiber",     counts.fiber,    CLASS_COLORS_HEX["fiber"]),
                ("Bead",      counts.bead,     CLASS_COLORS_HEX["bead"]),
                ("Fragment",  counts.fragment, CLASS_COLORS_HEX["fragment"]),
                ("Debris",    counts.debris,   CLASS_COLORS_HEX["debris"]),
                ("Film",      counts.film,     CLASS_COLORS_HEX["film"]),
            ]
            cards_html = '<div class="stat-grid">'
            for lbl, val, color in metric_rows:
                cards_html += (
                    f'<div class="stat-card">'
                    f'<div class="stat-val" style="color:{color}">{val}</div>'
                    f'<div class="stat-lbl">{lbl}</div>'
                    f'</div>'
                )
            cards_html += '</div>'
            st.markdown(cards_html, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            # ── Charts ───────────────────────────────────
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown('<div class="sec">Composition</div>', unsafe_allow_html=True)
                if counts.total > 0:
                    st.plotly_chart(donut(counts_dict), use_container_width=True)
                else:
                    st.info("No particles detected at this confidence level.")
            with c2:
                st.markdown('<div class="sec">Count by class</div>', unsafe_allow_html=True)
                st.plotly_chart(bar(counts_dict), use_container_width=True)

            # ── Downloads ────────────────────────────────
            if counts.total > 0:
                buf = io.BytesIO()
                ann.save(buf, format="PNG")
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "Download annotated image",
                        buf.getvalue(),
                        file_name=f"annotated_{uploaded.name}",
                        mime="image/png",
                    )
                with d2:
                    st.download_button(
                        "Download count CSV",
                        to_csv_str([counts.to_dict()]),
                        file_name=f"plastidetect_{Path(uploaded.name).stem}.csv",
                        mime="text/csv",
                    )


# ═══════════════════════════════════════════════════════════════
# TAB 2 — BATCH ANALYSIS
# ═══════════════════════════════════════════════════════════════
with tab_batch:
    batch_files = st.file_uploader(
        "Upload microscope images",
        type=["jpg", "jpeg", "png", "tiff", "tif"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if not batch_files:
        st.markdown(f"""
        <div class="info-panel">
            <b>Batch analysis</b><br>
            Upload multiple images at once to analyse an entire sample set.
            Results are aggregated across all images with per-class breakdowns
            and exportable CSV reports.
        </div>
        """, unsafe_allow_html=True)
    else:
        if sel_weights is None:
            st.warning("No model loaded.")
        else:
            if st.button("Run batch detection", key="run_batch"):
                model = load_model(str(sel_weights))
                rows  = []
                bar_prog = st.progress(0.0, text="Analysing…")
                for i, f in enumerate(batch_files):
                    img = Image.open(f).convert("RGB")
                    res = infer(model, img, conf_thresh, iou_thresh)
                    cnt = count_from_yolo_result(res, f.name)
                    rows.append(cnt.to_dict())
                    bar_prog.progress((i + 1) / len(batch_files), text=f"Analysing {f.name}…")
                bar_prog.empty()
                st.session_state["batch_results"] = rows

            if "batch_results" in st.session_state:
                df = pd.DataFrame(st.session_state["batch_results"])

                total_p = int(df["total"].sum())
                n_imgs  = len(df)
                avg_p   = round(total_p / n_imgs, 1) if n_imgs else 0
                max_p   = int(df["total"].max()) if n_imgs else 0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Images analysed", n_imgs)
                m2.metric("Total particles",  total_p)
                m3.metric("Avg per image",    avg_p)
                m4.metric("Max in one image", max_p)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="sec">Particle distribution per image</div>', unsafe_allow_html=True)
                st.plotly_chart(stacked_bar(df), use_container_width=True)

                ca, cb = st.columns(2, gap="large")
                with ca:
                    st.markdown('<div class="sec">Overall composition</div>', unsafe_allow_html=True)
                    totals = {cls: int(df[cls].sum()) for cls in CLASS_NAMES if cls in df.columns}
                    totals["total"] = total_p
                    st.plotly_chart(donut(totals), use_container_width=True)

                with cb:
                    st.markdown('<div class="sec">Particle count timeline</div>', unsafe_allow_html=True)
                    fig = px.line(df, x="image", y="total", markers=True,
                                  color_discrete_sequence=[ACCENT])
                    fig.update_traces(marker=dict(size=6))
                    fig.update_layout(**PLOTLY,
                        xaxis=dict(**GRID, tickangle=-40, title=""),
                        yaxis=dict(**GRID, title="Count"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown('<div class="sec">Results table</div>', unsafe_allow_html=True)
                st.dataframe(df, use_container_width=True, hide_index=True)

                st.download_button(
                    "Download full results CSV",
                    df.to_csv(index=False),
                    file_name=f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )


# ═══════════════════════════════════════════════════════════════
# TAB 3 — MODEL METRICS
# ═══════════════════════════════════════════════════════════════
with tab_metrics:
    csvs = list(PROJECT_ROOT.rglob("results.csv"))

    if not csvs:
        st.markdown(f"""
        <div class="info-panel">
            <b>No training results found.</b><br>
            Train the model first:<br>
            <code>python src/model/train.py</code><br><br>
            Once training completes the loss curves, mAP and per-class metrics will appear here.
        </div>
        """, unsafe_allow_html=True)
    else:
        latest = max(csvs, key=lambda p: p.stat().st_mtime)
        st.caption(f"Source: {latest.relative_to(PROJECT_ROOT)}")

        dfm = pd.read_csv(latest)
        dfm.columns = dfm.columns.str.strip()

        available = [c for c in dfm.columns if c.strip() not in ("", "epoch")]
        loss_cols = [c for c in available if "loss"  in c.lower()]
        perf_cols = [c for c in available if any(k in c.lower() for k in ("map", "precision", "recall"))]

        colors = [CLASS_COLORS_HEX["fiber"], ACCENT, CLASS_COLORS_HEX["debris"],
                  CLASS_COLORS_HEX["bead"],  CLASS_COLORS_HEX["fragment"], CLASS_COLORS_HEX["film"]]

        for title, cols in [("Loss curves", loss_cols), ("Performance metrics", perf_cols)]:
            if not cols:
                continue
            st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
            fig = go.Figure()
            for i, col in enumerate(cols):
                if col not in dfm.columns:
                    continue
                is_val = "val" in col.lower()
                fig.add_trace(go.Scatter(
                    x=dfm.index, y=dfm[col], name=col.strip(),
                    mode="lines",
                    line=dict(color=colors[i % len(colors)], width=1.8,
                              dash="dot" if is_val else "solid"),
                    opacity=0.9,
                ))
            fig.update_layout(
                **PLOTLY,
                xaxis=dict(**GRID, title="Epoch"),
                yaxis=dict(**GRID),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
            )
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw metrics table"):
            st.dataframe(dfm, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════
# TAB 4 — ABOUT
# ═══════════════════════════════════════════════════════════════
with tab_about:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown(f"""
## PlastiDetect

**PlastiDetect** uses deep learning to automate the detection and classification
of microplastic particles in microscope images of water samples — replacing slow,
subjective manual analysis with a consistent, scalable AI pipeline.

Microplastics (particles < 5 mm) are a pervasive pollutant found in oceans, rivers,
and drinking water worldwide. This tool enables environmental researchers and
lab analysts to process large image datasets efficiently.

---

### Model

| Parameter | Value |
|-----------|-------|
| Architecture | YOLOv8s |
| Task | Object detection |
| Pretrained on | COCO 2017 |
| Fine-tuned on | Micro Plastic Dataset (Kaggle) |
| Input size | 640 × 640 px |
| Parameters | 11.1M |
| Training | 124 epochs, early stopping |
| Hardware | NVIDIA RTX 3050 4GB |

---

### Results (validation set)

| Metric | Score |
|--------|-------|
| mAP50 | 0.769 |
| mAP50-95 | 0.459 |
| Precision | 0.798 |
| Recall | 0.699 |

---

### Quick start

```bash
# Convert dataset
python src/data/csv_to_yolo.py --input C:/path/to/archive

# Train
python src/model/train.py

# Evaluate
python src/model/evaluate.py --save-report

# Launch dashboard
streamlit run src/app/app.py
```

---

### References

- Jocher, G. et al. (2023). *Ultralytics YOLOv8*. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- Micro Plastic Dataset — Kaggle
        """)

    with col_right:
        st.markdown('<div class="sec">Per-class performance</div>', unsafe_allow_html=True)
        class_results = {
            "fiber":    (0.892, 0.972, 0.990),
            "bead":     (0.838, 0.462, 0.680),
            "fragment": (0.700, 0.566, 0.632),
            "debris":   (0.858, 1.000, 0.994),
            "film":     (0.701, 0.493, 0.549),
        }
        for cls, (p, r, m) in class_results.items():
            color = CLASS_COLORS_HEX[cls]
            st.markdown(
                f'<div style="margin-bottom:0.9rem;">'
                f'<div style="display:flex;justify-content:space-between;'
                f'font-size:0.82rem;margin-bottom:4px;">'
                f'<span style="color:{TXT_PRIMARY};font-weight:500">{cls}</span>'
                f'<span style="color:{TXT_MUTED}">mAP50 {m:.3f}</span></div>'
                f'<div style="background:{BORDER};border-radius:4px;height:6px;">'
                f'<div style="background:{color};width:{m*100:.1f}%;height:100%;'
                f'border-radius:4px;opacity:0.85"></div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(f'<div class="sec" style="margin-top:1.5rem">Dataset</div>', unsafe_allow_html=True)
        ds_stats = [
            ("Training images",   "577"),
            ("Validation images", "204"),
            ("Train annotations", "5,425"),
            ("Val annotations",   "1,701"),
            ("Classes",           "5"),
        ]
        for k, v in ds_stats:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:5px 0;border-bottom:1px solid {BORDER};'
                f'font-size:0.83rem;">'
                f'<span style="color:{TXT_MUTED}">{k}</span>'
                f'<span style="color:{TXT_PRIMARY};font-weight:500">{v}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ── Footer ───────────────────────────────────────────────────
st.markdown(f"""
<div style="text-align:center;padding:2.5rem 0 1rem 0;
border-top:1px solid {BORDER};margin-top:2rem;
font-size:0.75rem;color:{TXT_FAINT};letter-spacing:0.04em;">
    PlastiDetect &nbsp;·&nbsp; YOLOv8 &nbsp;·&nbsp; Ultralytics + Streamlit
</div>
""", unsafe_allow_html=True)
