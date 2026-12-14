# ==========================================
# MEDICAL TRIAGE AI - COMPLETE STREAMLIT APP
# (single file: theme + charts + app logic)
# Requires: pip install streamlit pandas numpy joblib plotly
# ==========================================

import os
import json
from html import escape as html_escape
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

try:
    from doctor_portal import doctor_portal
except Exception:
    doctor_portal = None

try:
    from supabase_client import get_admin_client
except Exception:
    get_admin_client = None


# ==========================================
# 1. PAGE CONFIGURATION (must be first st call)
# ==========================================

st.set_page_config(
    page_title="Medical Triage AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# 2. THEME, UI HELPERS AND CHARTS
# ==========================================

NAVY = "#0B1F3A"
TEAL = "#0EA5A4"
BLUE = "#2563EB"
INK = "#0F172A"
MUTED = "#64748B"
BG = "#F1F5F9"

TRIAGE_COLORS = {
    "1": "#DC2626",   # Immediate
    "2": "#EA580C",   # Emergent
    "3": "#F59E0B",   # Urgent
    "4": "#16A34A",   # Less urgent
    "5": "#2563EB",   # Non-urgent
}
TRIAGE_LABELS = {
    "1": "L1 Immediate",
    "2": "L2 Emergent",
    "3": "L3 Urgent",
    "4": "L4 Less Urgent",
    "5": "L5 Non-Urgent",
}
STATUS_COLORS = {
    "Pending": "#F59E0B",
    "Under Review": "#2563EB",
    "Reviewed": "#16A34A",
}


def apply_theme():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }

/* ---------- Page background: dark navy gradient with teal glow ---------- */
.stApp {
    background:
        radial-gradient(900px 500px at 8% -5%, rgba(20,184,166,.28), transparent 60%),
        radial-gradient(800px 500px at 100% 0%, rgba(59,130,246,.22), transparent 55%),
        linear-gradient(180deg, #0B1F3A 0%, #07142B 60%, #050D1D 100%);
    background-attachment: fixed;
    color: #E2E8F0;
}
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1450px; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #050B18, #0A1A33);
    border-right: 1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 10px; padding: 10px 12px; margin-bottom: 4px; transition: all .2s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #14B8A6, #0E7490);
}

/* ---------- Text ---------- */
h1, h2, h3, h4 { color: #F8FAFC !important; font-weight: 700 !important; letter-spacing: -0.3px; }
p, label, .stMarkdown, li { color: #CBD5E1; }
.stCaption, [data-testid="stCaptionContainer"] { color: #94A3B8 !important; }

/* ---------- Hero ---------- */
.hero {
    background: linear-gradient(120deg, #0E7490 0%, #0F766E 45%, #1D4ED8 120%);
    border: 1px solid rgba(255,255,255,.15);
    border-radius: 20px; padding: 32px 36px; margin-bottom: 22px;
    box-shadow: 0 16px 40px rgba(0,0,0,.35);
}
.hero h1 { color: #fff !important; margin: 0; font-size: 2.1rem; }
.hero p  { color: #E0F2FE !important; margin: 6px 0 16px 0; }
.pill {
    display: inline-block; background: rgba(255,255,255,.14); color: #fff;
    border: 1px solid rgba(255,255,255,.30); border-radius: 999px;
    padding: 5px 14px; font-size: 12px; margin: 0 8px 6px 0;
}

/* ---------- KPI cards (glass) ---------- */
.kpi {
    background: rgba(255,255,255,.06); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,.10); border-left: 5px solid var(--accent);
    border-radius: 16px; padding: 18px 20px; display: flex; gap: 14px; align-items: center;
    box-shadow: 0 8px 24px rgba(0,0,0,.25);
    transition: transform .18s ease, box-shadow .18s ease, background .18s ease;
}
.kpi:hover { transform: translateY(-4px); background: rgba(255,255,255,.10);
             box-shadow: 0 14px 30px rgba(0,0,0,.40); }
.kpi-icon {
    width: 48px; height: 48px; border-radius: 12px; font-size: 22px;
    display: flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--accent) 25%, transparent);
}
.kpi-label { font-size: 12px; font-weight: 600; color: #94A3B8; text-transform: uppercase; letter-spacing: .6px; }
.kpi-value { font-size: 28px; font-weight: 800; color: #F8FAFC; line-height: 1.1; }
.kpi-sub   { font-size: 12px; color: #94A3B8; }

.section-title { font-size: 1.05rem; font-weight: 700; color: #F8FAFC; margin: 6px 0 2px 0; }
.section-sub   { font-size: 12px; color: #94A3B8; margin-bottom: 4px; }

/* ---------- Native widgets ---------- */
[data-testid="stMetric"] {
    background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.10);
    border-radius: 14px; padding: 16px; box-shadow: 0 8px 24px rgba(0,0,0,.25);
}
[data-testid="stMetricLabel"] { color: #94A3B8 !important; }
[data-testid="stMetricValue"] { color: #5EEAD4 !important; font-weight: 800; }

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg, #14B8A6, #0E7490); color: #fff !important;
    border: none; border-radius: 10px; font-weight: 600; padding: 10px 18px; transition: all .2s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #2DD4BF, #14B8A6);
    box-shadow: 0 8px 20px rgba(20,184,166,.35); transform: translateY(-1px);
}

.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-baseweb="select"] > div {
    background: rgba(255,255,255,.07) !important; color: #F8FAFC !important;
    border: 1px solid rgba(255,255,255,.18) !important; border-radius: 10px !important;
}
.stTextInput input:focus, .stNumberInput input:focus {
    border-color: #14B8A6 !important;
    box-shadow: 0 0 0 2px rgba(20,184,166,.30) !important;
}

[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid rgba(255,255,255,.10); }
[data-testid="stExpander"], [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.10); border-radius: 14px;
}
hr { border-color: rgba(255,255,255,.12); }

.footer-text { text-align: center; color: #64748B; font-size: 12px; padding: 22px; }

/* ---------- Live critical alerts ---------- */
@keyframes pulse-red {
    0%   { box-shadow: 0 0 0 0 rgba(220,38,38,.55); }
    70%  { box-shadow: 0 0 0 14px rgba(220,38,38,0); }
    100% { box-shadow: 0 0 0 0 rgba(220,38,38,0); }
}
.alert-critical, .alert-urgent {
    border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; color: #FEE2E2;
}
.alert-critical {
    background: rgba(127,29,29,.60); border: 1px solid #DC2626; border-left: 6px solid #DC2626;
    animation: pulse-red 2s infinite;
}
.alert-urgent {
    background: rgba(124,45,18,.50); border: 1px solid #EA580C; border-left: 6px solid #EA580C; color: #FFEDD5;
}
.alert-title { font-weight: 700; color: #FFFFFF; font-size: 15px; }
</style>
""",
        unsafe_allow_html=True,
    )


def kpi_card(label, value, icon, color, sub=""):
    st.markdown(
        f'<div class="kpi" style="--accent:{color}">'
        f'<div class="kpi-icon">{icon}</div>'
        f'<div><div class="kpi-label">{html_escape(str(label))}</div>'
        f'<div class="kpi-value">{html_escape(str(value))}</div>'
        f'<div class="kpi-sub">{html_escape(str(sub))}</div></div></div>',
        unsafe_allow_html=True,
    )


def section(title, subtitle=""):
    st.markdown(
        f'<div class="section-title">{html_escape(str(title))}</div>'
        f'<div class="section-sub">{html_escape(str(subtitle))}</div>',
        unsafe_allow_html=True,
    )


def _style(fig, height=320):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def donut(labels, values, colors, center_text=""):
    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.68,
        marker=dict(colors=colors, line=dict(color="#0B1F3A", width=3)),
        textinfo="percent",
        sort=False,
    ))
    fig.add_annotation(
        text=center_text,
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=22, color="#F8FAFC", family="Inter"),
    )
    return _style(fig)


def triage_bar(counts):
    rows = [
        {"Level": TRIAGE_LABELS[k], "Patients": counts.get(k, 0), "key": k}
        for k in TRIAGE_LABELS
    ]
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Level",
        y="Patients",
        color="Level",
        color_discrete_map={TRIAGE_LABELS[k]: TRIAGE_COLORS[k] for k in TRIAGE_LABELS},
        text="Patients",
    )
    fig.update_traces(marker_line_width=0, textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, bargap=0.35)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return _style(fig)


def trend_area(df):
    fig = px.area(df, x="Date", y="Assessments", markers=True)
    fig.update_traces(line=dict(color=TEAL, width=3), fillcolor="rgba(14,165,164,0.18)")
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_xaxes(showgrid=False)
    return _style(fig)


def probability_compare_chart(prob_df):
    df = prob_df.copy()
    df["Triage Level"] = df["Triage Level"].astype(str)
    df["Label"] = df["Triage Level"].map(lambda k: TRIAGE_LABELS.get(k, f"Level {k}"))

    fig = go.Figure()
    fig.add_bar(
        name="AI model alone",
        y=df["Label"],
        x=df["Probability"] * 100,
        orientation="h",
        marker_color="#64748B",
        marker_line_width=0,
        text=[f"{v * 100:.1f}%" for v in df["Probability"]],
        textposition="outside",
    )
    fig.add_bar(
        name="After safety rules",
        y=df["Label"],
        x=df["After Safety Rule"] * 100,
        orientation="h",
        marker_color="#14B8A6",
        marker_line_width=0,
        text=[f"{v * 100:.1f}%" for v in df["After Safety Rule"]],
        textposition="outside",
    )
    fig.update_layout(barmode="group", xaxis_title=None, yaxis_title=None, bargap=0.25)
    fig.update_xaxes(range=[0, 115], gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, height=400)


def probability_chart(prob_df):
    df = prob_df.copy()
    df["Triage Level"] = df["Triage Level"].astype(str)
    df["Label"] = df["Triage Level"].map(lambda k: TRIAGE_LABELS.get(k, f"Level {k}"))
    df["Percent"] = df["Probability"] * 100
    fig = px.bar(
        df,
        x="Percent",
        y="Label",
        orientation="h",
        color="Triage Level",
        color_discrete_map=TRIAGE_COLORS,
        text=df["Percent"].map(lambda v: f"{v:.1f}%"),
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, bargap=0.3)
    fig.update_xaxes(range=[0, 105], gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, height=300)


def confidence_gauge(confidence, threshold):
    value = confidence * 100
    color = "#16A34A" if confidence >= threshold else "#F59E0B"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(suffix="%", font=dict(size=34, color="#F8FAFC")),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color=color, thickness=0.28),
            bgcolor="#1E3A5F",
            borderwidth=0,
            threshold=dict(
                line=dict(color="#F8FAFC", width=3),
                thickness=0.8,
                value=threshold * 100,