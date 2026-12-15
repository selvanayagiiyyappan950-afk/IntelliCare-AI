# ==========================================
# INTELLICARE AI - COMPLETE STREAMLIT APP
# (single file: theme + charts + app logic)
# Requires: pip install streamlit pandas numpy joblib plotly
# ==========================================

import os
import hmac
import time
from html import escape as html_escape
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timezone

from doctor_portal import doctor_portal
from supabase_client import get_admin_client


# ==========================================
# 0. PROJECT BRANDING (change the name only here)
# ==========================================

APP_NAME = "IntelliCare AI"
APP_ICON = "🩺"
APP_TAGLINE = "AI-powered triage, doctor management and clinical decision support"


# ==========================================
# 1. PAGE CONFIGURATION (must be first st call)
# ==========================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# 2. THEME, UI HELPERS AND CHARTS
# ==========================================

# ------------------------------------------------------------------
# PALETTE
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# THEME CSS
# ------------------------------------------------------------------
def apply_theme():
    st.markdown("""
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
.stTextInput input:focus, .stNumberInput input:focus { border-color: #14B8A6 !important;
    box-shadow: 0 0 0 2px rgba(20,184,166,.30) !important; }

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
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# SMALL UI HELPERS
# ------------------------------------------------------------------
def kpi_card(label, value, icon, color, sub=""):
    st.markdown(
        f'<div class="kpi" style="--accent:{color}">'
        f'<div class="kpi-icon">{icon}</div>'
        f'<div><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div></div>',
        unsafe_allow_html=True,
    )


def section(title, subtitle=""):
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-sub">{subtitle}</div>',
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


# ------------------------------------------------------------------
# CHARTS
# ------------------------------------------------------------------
def donut(labels, values, colors, center_text=""):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.68,
        marker=dict(colors=colors, line=dict(color="#0B1F3A", width=3)),
        textinfo="percent", sort=False,
    ))
    fig.add_annotation(text=center_text, x=0.5, y=0.5, showarrow=False,
                       font=dict(size=22, color="#F8FAFC", family="Inter"))
    return _style(fig)


def triage_bar(counts):
    """counts: dict like {"1": 4, "3": 10}"""
    rows = [{"Level": TRIAGE_LABELS[k], "Patients": counts.get(k, 0), "key": k}
            for k in TRIAGE_LABELS]
    df = pd.DataFrame(rows)
    fig = px.bar(df, x="Level", y="Patients", color="Level",
                 color_discrete_map={TRIAGE_LABELS[k]: TRIAGE_COLORS[k] for k in TRIAGE_LABELS},
                 text="Patients")
    fig.update_traces(marker_line_width=0, textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, bargap=0.35)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return _style(fig)


def trend_area(df):
    fig = px.area(df, x="Date", y="Assessments", markers=True)
    fig.update_traces(line=dict(color=TEAL, width=3),
                      fillcolor="rgba(14,165,164,0.18)")
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_xaxes(showgrid=False)
    return _style(fig)


def probability_compare_chart(prob_df):
    """Grouped bars: AI model alone vs after the clinical safety rules."""
    df = prob_df.copy()
    df["Triage Level"] = df["Triage Level"].astype(str)
    df["Label"] = df["Triage Level"].map(lambda k: TRIAGE_LABELS.get(k, f"Level {k}"))

    fig = go.Figure()
    fig.add_bar(
        name="AI model alone", y=df["Label"], x=df["Probability"] * 100, orientation="h",
        marker_color="#64748B", marker_line_width=0,
        text=[f"{v * 100:.1f}%" for v in df["Probability"]], textposition="outside",
    )
    fig.add_bar(
        name="After safety rules", y=df["Label"], x=df["After Safety Rule"] * 100, orientation="h",
        marker_color="#14B8A6", marker_line_width=0,
        text=[f"{v * 100:.1f}%" for v in df["After Safety Rule"]], textposition="outside",
    )
    fig.update_layout(barmode="group", xaxis_title=None, yaxis_title=None, bargap=0.25)
    fig.update_xaxes(range=[0, 115], gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, height=400)


def probability_chart(prob_df):
    """prob_df columns: 'Triage Level', 'Probability'  (use in Patient Assessment)"""
    df = prob_df.copy()
    df["Triage Level"] = df["Triage Level"].astype(str)
    df["Label"] = df["Triage Level"].map(lambda k: TRIAGE_LABELS.get(k, f"Level {k}"))
    df["Percent"] = df["Probability"] * 100
    fig = px.bar(df, x="Percent", y="Label", orientation="h", color="Triage Level",
                 color_discrete_map=TRIAGE_COLORS, text=df["Percent"].map(lambda v: f"{v:.1f}%"))
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, bargap=0.3)
    fig.update_xaxes(range=[0, 105], gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, height=300)


def confidence_gauge(confidence, threshold):
    value = confidence * 100
    color = "#16A34A" if confidence >= threshold else "#F59E0B"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number=dict(suffix="%", font=dict(size=34, color="#F8FAFC")),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color=color, thickness=0.28),
            bgcolor="#1E3A5F", borderwidth=0,
            threshold=dict(line=dict(color="#F8FAFC", width=3), thickness=0.8,
                           value=threshold * 100),
        ),
    ))
    return _style(fig, height=240)


# ------------------------------------------------------------------
# MAIN DASHBOARD
# ------------------------------------------------------------------
def _patient_data(p):
    data = p.get("patient_data") or {}
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            data = {}
    return data if isinstance(data, dict) else {}


# ==========================================
# 10E. AI vs DOCTOR (used by dashboard)
# ==========================================

def _to_level(value):
    try:
        level = int(float(value))
        return level if 1 <= level <= 5 else None
    except (ValueError, TypeError):
        return None


def render_ai_vs_doctor(patients):

    section("🤝 AI vs Doctor Agreement",
            "How often doctors confirm the AI's triage level")

    pairs = []
    for p in patients:
        final = _to_level(p.get("final_triage"))
        ai = _to_level(_patient_data(p).get("predicted_triage"))
        if final is not None and ai is not None:
            pairs.append((ai, final))

    if not pairs:
        st.info(
            "No doctor feedback yet. Doctors can mark 'agree / disagree' "
            "for each assessment in the Doctor Portal."
        )
        return

    total = len(pairs)
    agree = sum(1 for a, f in pairs if a == f)
    under = sum(1 for a, f in pairs if a > f)     # AI less urgent than doctor
    over = sum(1 for a, f in pairs if a < f)      # AI more urgent than doctor

    k = st.columns(4)
    with k[0]: kpi_card("AI Accuracy vs Doctors", f"{agree / total * 100:.0f}%", "🎯", "#22C55E",
                        f"{agree} of {total} confirmed")
    with k[1]: kpi_card("Doctor Reviewed", total, "🩺", TEAL, "Assessments with feedback")
    with k[2]: kpi_card("AI Under-triaged", under, "⚠️", "#DC2626", "AI less urgent than doctor")
    with k[3]: kpi_card("AI Over-triaged", over, "🔼", "#F59E0B", "AI more urgent than doctor")

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:
        matrix = np.zeros((5, 5), dtype=int)
        for a, f in pairs:
            matrix[a - 1][f - 1] += 1

        labels = [f"L{i}" for i in range(1, 6)]
        fig = go.Figure(go.Heatmap(
            z=matrix, x=labels, y=labels, texttemplate="%{z}", showscale=False,
            colorscale=[[0, "rgba(255,255,255,0.04)"], [1, "#14B8A6"]],
            xgap=3, ygap=3,
        ))
        fig.update_xaxes(title="Doctor's final level")
        fig.update_yaxes(title="AI predicted level", autorange="reversed")
        st.markdown("**Confusion matrix** (diagonal = AI and doctor agree)")
        show(_style(fig, height=340))

    with right:
        st.markdown("**Agreement breakdown**")
        show(donut(
            ["Agree", "AI under-triaged", "AI over-triaged"],
            [agree, under, over],
            ["#22C55E", "#DC2626", "#F59E0B"],
            f"{agree / total * 100:.0f}%",
        ))

    st.caption(
        "Under-triage means the AI predicted a less urgent level than the doctor's final "
        "decision, which is the safety-critical error to watch."
    )


def _live(run_every):
    """Auto-refresh a function every N seconds (needs Streamlit 1.37+, otherwise runs once)."""
    def decorator(func):
        if hasattr(st, "fragment"):
            return st.fragment(run_every=run_every)(func)
        return func
    return decorator


def _waiting_text(created_at):
    try:
        created = pd.to_datetime(created_at, utc=True)
        minutes = max(int((datetime.now(timezone.utc) - created).total_seconds() // 60), 0)
    except Exception:
        return ""
    if minutes < 60:
        return f"waiting {minutes} min"
    return f"waiting {minutes // 60}h {minutes % 60}m"


@_live(20)
def admin_critical_alerts():
    """Live panel: critical (L1/L2) cases that still need a doctor's review."""

    try:
        client = get_database()
        rows = (
            client.table("patient_assignments")
            .select("id, patient_code, assigned_doctor, review_status, created_at, patient_data")
            .neq("review_status", "reviewed")
            .execute().data or []
        )
        doctors = client.table("doctors").select("id, full_name").execute().data or []
    except Exception as e:
        st.caption(f"Live alerts unavailable: {e}")
        return

    names = {d["id"]: d.get("full_name", "Doctor") for d in doctors}

    critical = []
    for row in rows:
        level = _to_level(_patient_data(row).get("predicted_triage"))
        if level in (1, 2):
            critical.append((level, row))

    critical.sort(key=lambda item: (item[0], str(item[1].get("created_at"))))

    unassigned = [(lvl, r) for lvl, r in critical if not r.get("assigned_doctor")]
    assigned = [(lvl, r) for lvl, r in critical if r.get("assigned_doctor")]

    for level, row in unassigned:
        css = "alert-critical" if level == 1 else "alert-urgent"
        st.markdown(
            f'<div class="{css}"><span class="alert-title">🚨 UNASSIGNED {TRIAGE_LABELS[str(level)].upper()}: '
            f'Patient {html_escape(str(row.get("patient_code")))} has no doctor</span><br>'
            f'<span style="font-size:13px;">Visible to every approved doctor · '
            f'{_waiting_text(row.get("created_at"))}</span></div>',
            unsafe_allow_html=True,
        )

    if unassigned:
        st.caption("➡️ Assign these from the **Patient Assignments** page, or any approved doctor can take over.")

    if assigned:
        lines = "".join(
            f'<div style="font-size:13px;margin-top:4px;">• {html_escape(str(r.get("patient_code")))} · '
            f'{TRIAGE_LABELS[str(lvl)]} · {html_escape(doctor_label(names.get(r.get("assigned_doctor"))))} · '
            f'{_waiting_text(r.get("created_at"))}</div>'
            for lvl, r in assigned[:6]
        )
        st.markdown(
            f'<div class="alert-urgent"><span class="alert-title">⏳ {len(assigned)} critical case(s) '
            f'waiting for doctor review</span>{lines}</div>',
            unsafe_allow_html=True,
        )

    if not critical:
        st.success("✅ No critical cases are waiting for review.")

    live_note = "" if hasattr(st, "fragment") else " · upgrade Streamlit (1.37+) for auto refresh"
    st.caption(f"🔄 Live alerts · last checked {datetime.now():%H:%M:%S}{live_note}")


def render_reassign_panel(client, patients, doctors):
    """Admin tool: move an open case to another approved doctor (or assign an unassigned one)."""

    flash = st.session_state.pop("reassign_flash", None)
    if flash:
        st.success(flash)

    approved = [d for d in doctors if (d.get("approval_status") or "").lower() == "approved"]

    if not approved:
        st.info("No approved doctors available to assign.")
        return

    try:
        load = _doctor_workloads(client, [d["id"] for d in approved])
    except Exception:
        load = {}

    def is_available(d):
        return (d.get("availability") or "").lower() == "available"

    # best candidate first: available doctors, then fewest open cases
    approved.sort(key=lambda d: (not is_available(d), load.get(d["id"], 0), str(d.get("full_name") or "")))
    doctor_ids = [d["id"] for d in approved]
    labels = {
        d["id"]: (
            f"{doctor_label(d.get('full_name'))} · "
            f"{'🟢 available' if is_available(d) else '⚪ unavailable'} · "
            f"{load.get(d['id'], 0)} open"
        )
        for d in approved
    }
    names = {d["id"]: d.get("full_name") for d in doctors}

    view = st.radio(
        "Show", ["All open cases", "Unassigned only"],
        horizontal=True, key="reassign_filter",
    )

    cases = [p for p in patients if (p.get("review_status") or "pending").lower() != "reviewed"]
    if view == "Unassigned only":
        cases = [p for p in cases if not p.get("assigned_doctor")]

    cases.sort(key=lambda p: (
        _to_level(_patient_data(p).get("predicted_triage")) or 9,
        str(p.get("created_at")),
    ))

    if not cases:
        st.success("No open cases to reassign.")
        return

    for patient in cases[:20]:

        row_id = patient["id"]
        code = html_escape(str(patient.get("patient_code")))
        level = _to_level(_patient_data(patient).get("predicted_triage"))
        level_key = str(level) if level else None
        current = patient.get("assigned_doctor")

        with st.container(border=True):

            c1, c2, c3, c4 = st.columns([1.6, 1.6, 2.6, 1])

            with c1:
                badge = (
                    f'<span style="background:{TRIAGE_COLORS.get(level_key, "#64748B")};color:#fff;'
                    f'padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600;">'
                    f'{TRIAGE_LABELS.get(level_key, "No level")}</span>'
                )
                st.markdown(
                    f'<b>{code}</b><br>{badge} '
                    f'<span style="font-size:12px;color:#94A3B8;">{_waiting_text(patient.get("created_at"))}</span>',
                    unsafe_allow_html=True,
                )

            with c2:
                if not current:
                    st.markdown("⚠️ **UNASSIGNED**")
                else:
                    st.markdown(f"Now: **{doctor_label(names.get(current, 'Unknown doctor'))}**")

            with c3:
                chosen = st.selectbox(
                    "Assign to",
                    doctor_ids,
                    index=doctor_ids.index(current) if current in doctor_ids else 0,
                    format_func=lambda doctor_id: labels[doctor_id],
                    key=f"reassign_to_{row_id}",
                    label_visibility="collapsed",
                )

            with c4:
                if st.button(
                    "Reassign" if current else "Assign",
                    key=f"reassign_btn_{row_id}",
                    disabled=(chosen == current),
                    use_container_width=True,
                ):
                    try:
                        result = (
                            client.table("patient_assignments")
                            .update({"assigned_doctor": chosen, "review_status": "pending"})
                            .eq("id", row_id)
                            .execute()
                        )
                        if result.data:
                            st.session_state["reassign_flash"] = (
                                f"Patient {patient.get('patient_code')} assigned to "
                                f"{doctor_label(names.get(chosen))}."
                            )
                            st.rerun()
                        else:
                            st.error("No row was changed. Check the patient record and try again.")
                    except Exception as e:
                        st.error(f"Reassign failed: {e}")

    if len(cases) > 20:
        st.caption(f"Showing the 20 most urgent of {len(cases)} open cases.")

    st.caption(
        "Reassigning sets the case back to 'pending' for the new doctor. "
        "Doctor notes and AI details are kept."
    )


def render_dashboard(client, banner_path=None):
    try:
        patients = (client.table("patient_assignments").select("*")
                    .order("created_at", desc=True).execute().data or [])
        doctors = client.table("doctors").select("*").execute().data or []
    except Exception as e:
        st.error(f"Unable to load dashboard data: {e}")
        return

    # ---------- numbers ----------
    status = lambda p: (p.get("review_status") or "pending").lower()
    pending = sum(status(p) == "pending" for p in patients)
    under = sum(status(p) == "under_review" for p in patients)
    done = sum(status(p) == "reviewed" for p in patients)

    unique_patients = len({str(p["patient_code"]) for p in patients if p.get("patient_code")})
    approved = [d for d in doctors if (d.get("approval_status") or "pending").lower() == "approved"]
    available = sum((d.get("availability") or "").lower() == "available" for d in approved)
    unavailable = len(approved) - available

    triage_counts, confidences, flagged = {}, [], 0
    for p in patients:
        d = _patient_data(p)
        lvl = d.get("predicted_triage")
        if lvl is not None:
            triage_counts[str(lvl)] = triage_counts.get(str(lvl), 0) + 1
        if isinstance(d.get("confidence"), (int, float)):
            confidences.append(d["confidence"])
        if d.get("needs_doctor_review"):
            flagged += 1
    critical = triage_counts.get("1", 0) + triage_counts.get("2", 0)
    avg_conf = f"{sum(confidences) / len(confidences) * 100:.1f}%" if confidences else "—"

    # ---------- hero ----------
    st.markdown(
        f'<div class="hero"><h1>{APP_ICON} {APP_NAME}</h1>'
        f'<p>{APP_TAGLINE}</p>'
        f'<span class="pill">📅 {datetime.now():%d %b %Y}</span>'
        f'<span class="pill">🚨 {critical} critical cases</span>'
        f'<span class="pill">👨‍⚕️ {available} doctors available</span>'
        f'<span class="pill">⏳ {pending} awaiting review</span></div>',
        unsafe_allow_html=True,
    )

    admin_critical_alerts()

    with st.expander("🔁 Reassign patients (admin)"):
        render_reassign_panel(client, patients, doctors)

    # ---------- KPI rows ----------
    c = st.columns(4)
    with c[0]: kpi_card("Patients", unique_patients, "🧑", BLUE, "Unique patient IDs")
    with c[1]: kpi_card("Assessments", len(patients), "📋", TEAL, "All triage records")
    with c[2]: kpi_card("Critical (L1-L2)", critical, "🚨", "#DC2626", "Needs immediate attention")
    with c[3]: kpi_card("Avg AI Confidence", avg_conf, "🎯", "#7C3AED", f"{flagged} flagged for review")

    st.write("")
    c = st.columns(4)
    with c[0]: kpi_card("Pending", pending, "⏳", "#F59E0B", "Waiting for doctor")
    with c[1]: kpi_card("Under Review", under, "🔍", BLUE, "Doctor working on it")
    with c[2]: kpi_card("Reviewed", done, "✅", "#16A34A", "Completed")
    with c[3]: kpi_card("Doctors Online", f"{available}/{len(approved)}", "👨‍⚕️", TEAL,
                        f"{len(doctors)} registered")

    st.write("")

    # ---------- charts row 1 ----------
    left, right = st.columns([1, 1.4])
    with left:
        section("🩺 Review Workflow", "Where each assessment currently stands")
        if patients:
            show(donut(list(STATUS_COLORS), [pending, under, done],
                       list(STATUS_COLORS.values()), f"{len(patients)}<br><span style='font-size:12px'>total</span>"))
        else:
            st.info("No assessments yet.")
    with right:
        section("🚦 Predicted Triage Levels", "Severity distribution across all AI predictions")
        if triage_counts:
            show(triage_bar(triage_counts))
        else:
            st.info("No prediction records available yet.")

    # ---------- charts row 2 ----------
    left, right = st.columns([1.4, 1])
    with left:
        section("📈 Assessment Activity", "Number of assessments per day")
        times = pd.to_datetime([p.get("created_at") for p in patients], errors="coerce", utc=True)
        times = pd.Series(times).dropna()
        if len(times):
            trend = (times.dt.date.value_counts().sort_index()
                     .rename_axis("Date").reset_index(name="Assessments"))
            show(trend_area(trend))
        else:
            st.info("Not enough data for a trend yet.")
    with right:
        section("👨‍⚕️ Doctor Availability", "Approved doctors only")
        if approved:
            show(donut(["Available", "Unavailable"], [available, unavailable],
                       ["#22C55E", "#475569"], f"{available}/{len(approved)}"))
        else:
            st.info("No approved doctors yet.")

    st.divider()

    st.divider()
    render_ai_vs_doctor(patients)

    st.divider()

    # ---------- tables ----------
    doctor_names = {d["id"]: d.get("full_name", "Doctor") for d in doctors}
    icons = {"pending": "🟡 Pending", "under_review": "🔵 Under Review", "reviewed": "🟢 Reviewed"}

    left, right = st.columns([1.5, 1])
    with left:
        section("🕒 Recent Patient Assessments", "Latest 10 records")
        if patients:
            rows = []
            for p in patients[:10]:
                d = _patient_data(p)
                lvl = d.get("predicted_triage")
                rows.append({
                    "Patient ID": p.get("patient_code"),
                    "Triage": TRIAGE_LABELS.get(str(lvl), "—"),
                    "Status": icons.get(status(p), status(p).title()),
                    "Doctor": doctor_names.get(p.get("assigned_doctor"), "Not assigned"),
                    "Created": str(p.get("created_at", ""))[:16].replace("T", " "),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No patient assessments found.")
    with right:
        section("🩺 Doctor Roster", "Approval and availability")
        if doctors:
            st.dataframe(pd.DataFrame([{
                "Doctor": d.get("full_name"),
                "Approval": (d.get("approval_status") or "pending").title(),
                "Availability": ("🟢 " if (d.get("availability") or "").lower() == "available" else "⚪ ")
                                + (d.get("availability") or "unknown").title(),
            } for d in doctors]), use_container_width=True, hide_index=True)
        else:
            st.info("No doctor profiles available.")


apply_theme()

# ==========================================
# 3. CONSTANTS
# ==========================================

MODEL_FILE = "triage_calibrated_model.pkl"
SCHEMA_FILE = "feature_schema.json"
BANNER_FILE = os.path.join("assets", "hospital_banner.png")


# ==========================================
# 4. LOAD MODEL AND FEATURE SCHEMA
# ==========================================

@st.cache_resource
def load_resources():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")
    if not os.path.exists(SCHEMA_FILE):
        raise FileNotFoundError(f"Feature schema not found: {SCHEMA_FILE}")

    model = joblib.load(MODEL_FILE)
    with open(SCHEMA_FILE, "r", encoding="utf-8") as file:
        schema = json.load(file)
    return model, schema


# ==========================================
# 5. DATABASE
# ==========================================

def get_database():
    return get_admin_client()


# ==========================================
# 6. HELPER FUNCTIONS
# ==========================================

def calculate_age_group(age):
    if age < 18:
        return "pediatric"
    elif age < 40:
        return "young_adult"
    elif age < 65:
        return "middle_aged"
    return "elderly"


def safe_json_value(value):
    if isinstance(value, dict):
        return {str(k): safe_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [safe_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# ------------------------------------------------------------------
# CLINICAL SAFETY RULES
# The AI model does not receive injury location or the red-flag signs below,
# so these rules act as a safety net on top of the model.
# Levels: 1 = most urgent ... 5 = least urgent. Rules only ever make the level MORE urgent.
# ------------------------------------------------------------------

CONSCIOUSNESS_OPTIONS = ["Alert", "Responds to voice", "Responds to pain only", "Unconscious"]
BREATHING_OPTIONS = ["Normal", "Abnormal", "Not breathing"]
YES_NO_OPTIONS = ["No", "Yes"]

MIN_TRIAGE_BY_INJURY = {
    "Head": 3,
}


def evaluate_safety_rules(injury_location, red_flags):
    """Returns a list of (most_urgent_allowed_level, reason) for every rule that fired."""
    red_flags = red_flags or {}
    triggers = []

    if injury_location in MIN_TRIAGE_BY_INJURY:
        triggers.append((MIN_TRIAGE_BY_INJURY[injury_location], f"{injury_location} injury"))

    critical_signs = 0

    consciousness = red_flags.get("consciousness")
    if consciousness == "Unconscious":
        triggers.append((1, "Unconscious"))
        critical_signs += 1
    elif consciousness == "Responds to pain only":
        triggers.append((2, "Responds to pain only"))
        critical_signs += 1

    breathing = red_flags.get("breathing")
    if breathing == "Not breathing":
        triggers.append((1, "Not breathing"))
        critical_signs += 1
    elif breathing == "Abnormal":
        triggers.append((2, "Abnormal breathing"))
        critical_signs += 1

    if red_flags.get("seizure") == "Yes":
        triggers.append((2, "Seizure"))
        critical_signs += 1

    if red_flags.get("severe_bleeding") == "Yes":
        triggers.append((2, "Severe bleeding"))
        critical_signs += 1

    if critical_signs >= 2:
        triggers.append((1, f"{critical_signs} critical signs together"))

    return triggers


def apply_safety_rules(model_level, injury_location, red_flags=None):
    """
    Returns (final_level, rule_note).
    If any rule requires a MORE urgent level than the model predicted,
    the level is raised to the most urgent level required.
    """
    try:
        model_level = int(float(model_level))
    except (ValueError, TypeError):
        return model_level, None

    triggers = evaluate_safety_rules(injury_location, red_flags)

    if not triggers:
        return model_level, None

    required_level = min(level for level, _ in triggers)

    if model_level > required_level:
        reasons = "; ".join(reason for _, reason in triggers)
        return required_level, (
            f"Raised from Level {model_level} to Level {required_level} because: {reasons}."
        )

    return model_level, None


def get_triage_description(level):
    descriptions = {
        1: "Immediate / Resuscitation",
        2: "Emergent",
        3: "Urgent",
        4: "Less Urgent",
        5: "Non-Urgent",
    }
    try:
        return descriptions.get(int(level), "Classification unavailable")
    except (ValueError, TypeError):
        return "Classification unavailable"


# ==========================================
# 7. AUTOMATIC DOCTOR ASSIGNMENT
# ==========================================

def _doctor_workloads(client, doctor_ids):
    """Open (not reviewed) cases per doctor. Critical L1/L2 cases count double."""
    load = {doctor_id: 0 for doctor_id in doctor_ids}

    if not doctor_ids:
        return load

    rows = (
        client.table("patient_assignments")
        .select("assigned_doctor, review_status, patient_data")
        .in_("assigned_doctor", list(doctor_ids))
        .neq("review_status", "reviewed")
        .execute().data or []
    )

    for row in rows:
        doctor_id = row.get("assigned_doctor")
        if doctor_id in load:
            level = _to_level(_patient_data(row).get("predicted_triage"))
            load[doctor_id] += 2 if level in (1, 2) else 1

    return load


def assign_patient_to_doctor(patient_code, patient_data):
    """
    Smart assignment:
      * only approved AND available doctors are considered
      * L3-L5 repeat patients go back to their previous doctor (continuity of care)
      * everyone else goes to the doctor with the LEAST open workload
        (critical L1/L2 cases count double)
      * if no doctor is available the patient is saved as UNASSIGNED; critical cases
        are then highlighted to all approved doctors and on the admin dashboard
    """
    client = get_database()

    assigned_doctor = None
    doctor_name = "Not assigned"

    level = _to_level(patient_data.get("predicted_triage"))
    is_critical = level in (1, 2)

    available = []
    try:
        available = (
            client.table("doctors")
            .select("id, full_name")
            .eq("availability", "available")
            .eq("approval_status", "approved")
            .execute().data or []
        )
    except Exception as e:
        st.warning(f"Doctor lookup issue: {e}")

    if available:

        by_id = {d["id"]: d for d in available}
        chosen = None

        # continuity of care for non-critical repeat patients
        if not is_critical:
            try:
                previous = (
                    client.table("patient_assignments")
                    .select("assigned_doctor")
                    .eq("patient_code", patient_code)
                    .order("created_at", desc=True)
                    .limit(1)
                    .execute()
                )
                if previous.data and previous.data[0].get("assigned_doctor") in by_id:
                    chosen = previous.data[0]["assigned_doctor"]
            except Exception as e:
                st.warning(f"Previous assignment lookup issue: {e}")

        # otherwise: least busy available doctor
        if chosen is None:
            try:
                load = _doctor_workloads(client, list(by_id))
            except Exception as e:
                st.warning(f"Workload lookup issue: {e}")
                load = {}

            chosen = min(
                by_id,
                key=lambda doctor_id: (
                    load.get(doctor_id, 0),
                    str(by_id[doctor_id].get("full_name") or ""),
                ),
            )

        assigned_doctor = chosen
        doctor_name = by_id[chosen].get("full_name", "Doctor")

    # Save patient assessment
    try:
        record = {
            "patient_code": patient_code,
            "assigned_doctor": assigned_doctor,
            "review_status": "pending",
            "doctor_notes": "",
            "patient_data": safe_json_value(patient_data),
        }
        response = client.table("patient_assignments").insert(record).execute()
        if response.data:
            return True, doctor_name
        return False, doctor_name
    except Exception as e:
        st.error(f"Unable to save patient assessment: {e}")
        return False, doctor_name


# ==========================================
# 8. MAIN ADMIN DASHBOARD
# ==========================================

def show_main_dashboard():
    render_dashboard(get_database())


# ==========================================
# 9. ADMIN DOCTOR MANAGEMENT
# ==========================================

def doctor_label(name):
    """'Demo' or 'Dr. Demo' -> 'Dr. Demo' (never 'Dr. Dr. Demo')."""
    clean = str(name or "Unknown").strip()
    if clean.lower().startswith("dr.") or clean.lower().startswith("dr "):
        clean = clean[3:].strip()
    return f"Dr. {clean}"


def show_doctor_management():

    st.title("👨‍⚕️ Admin Doctor Management")
    st.caption("Manage doctor registrations, approvals and availability.")

    try:
        client = get_database()
        response = (
            client.table("doctors")
            .select("*")
            .order("created_at", desc=True)
            .execute()
        )
        doctors = response.data or []

        if not doctors:
            st.info("No doctor registrations found.")
            return

        def approval(d):
            return (d.get("approval_status") or "pending").lower()

        pending = [d for d in doctors if approval(d) == "pending"]
        approved = [d for d in doctors if approval(d) == "approved"]
        rejected = [d for d in doctors if approval(d) == "rejected"]

        c1, c2, c3 = st.columns(3)
        with c1: kpi_card("Total Doctors", len(doctors), "👨‍⚕️", BLUE, "All registrations")
        with c2: kpi_card("Pending Approvals", len(pending), "⏳", "#F59E0B", "Waiting for admin")
        with c3: kpi_card("Approved Doctors", len(approved), "✅", "#22C55E", "Active on platform")

        st.divider()

        # ---------- Pending ----------
        section("⏳ Pending Doctor Approvals", "Approve or reject new registrations")

        if pending:
            for doctor in pending:
                doctor_id = doctor.get("id")
                doctor_name = doctor.get("full_name", "Unknown")

                with st.container(border=True):
                    st.write(f"**{doctor_label(doctor_name)}**")
                    st.caption(f"Doctor ID: {doctor_id}")
                    st.write(f"Availability: {doctor.get('availability', 'unknown')}")

                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("✅ Approve", key=f"approve_{doctor_id}", use_container_width=True):
                            try:
                                client.table("doctors").update(
                                    {"approval_status": "approved"}
                                ).eq("id", doctor_id).execute()
                                st.success("Doctor approved successfully.")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Approval failed: {e}")
                    with col2:
                        if st.button("❌ Reject", key=f"reject_{doctor_id}", use_container_width=True):
                            try:
                                client.table("doctors").update(
                                    {"approval_status": "rejected", "availability": "unavailable"}
                                ).eq("id", doctor_id).execute()
                                st.warning("Doctor rejected.")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Rejection failed: {e}")
        else:
            st.success("No pending doctor approvals.")

        st.divider()

        # ---------- Approved ----------
        section("✅ Approved Doctors", "Manage availability or deactivate")

        if approved:
            for doctor in approved:
                doctor_id = doctor.get("id")
                doctor_name = doctor.get("full_name", "Unknown")
                current_availability = (doctor.get("availability") or "unavailable").lower()

                with st.expander(doctor_label(doctor_name)):
                    st.write(f"Doctor ID: {doctor_id}")
                    st.write("Approval Status: Approved")

                    new_availability = st.selectbox(
                        "Doctor Availability",
                        ["available", "unavailable"],
                        index=0 if current_availability == "available" else 1,
                        key=f"availability_{doctor_id}",
                    )

                    if st.button("Update Availability", key=f"update_availability_{doctor_id}"):
                        try:
                            client.table("doctors").update(
                                {"availability": new_availability}
                            ).eq("id", doctor_id).execute()
                            st.success("Availability updated.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Update failed: {e}")

                    if st.button("Deactivate Doctor", key=f"deactivate_{doctor_id}"):
                        try:
                            client.table("doctors").update(
                                {"approval_status": "rejected", "availability": "unavailable"}
                            ).eq("id", doctor_id).execute()
                            st.success("Doctor deactivated.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Deactivation failed: {e}")
        else:
            st.info("No approved doctors available.")

        st.divider()

        # ---------- Rejected ----------
        section("❌ Rejected / Deactivated Doctors", "Restore approval if needed")

        if rejected:
            for doctor in rejected:
                doctor_id = doctor.get("id")
                doctor_name = doctor.get("full_name", "Unknown")

                with st.expander(doctor_label(doctor_name)):
                    st.caption(f"Doctor ID: {doctor_id}")
                    if st.button("Restore Approval", key=f"restore_{doctor_id}"):
                        try:
                            client.table("doctors").update(
                                {"approval_status": "approved", "availability": "unavailable"}
                            ).eq("id", doctor_id).execute()
                            st.success("Doctor approval restored.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Restore failed: {e}")
        else:
            st.info("No rejected doctors.")

    except Exception as e:
        st.error(f"Unable to load doctor management: {e}")


# ==========================================
# 10. PATIENT ASSESSMENT
# ==========================================

def show_patient_assessment():

    st.title("🧑 Patient Assessment")
    st.caption("Enter patient details and clinical measurements for academic AI triage prediction.")

    try:
        model, schema = load_resources()
    except Exception as e:
        st.error(f"Unable to load AI model: {e}")
        return

    st.sidebar.divider()
    confidence_threshold = st.sidebar.slider(
        "AI Confidence Threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.80,
        step=0.05,
        help="Below this threshold, human review is recommended.",
    )

    section("📝 Patient Registration", "Basic patient and visit details")

    with st.form("patient_assessment_form"):

        col1, col2 = st.columns(2)

        with col1:
            patient_name = st.text_input("Patient Name")
            patient_code = st.text_input("Patient ID", placeholder="Example: P101")
            accident_type = st.selectbox(
                "Accident / Visit Type",
                ["Road Accident", "Fall", "Burn", "Other", "Medical Emergency"],
            )

        with col2:
            injury_location = st.selectbox(
                "Injury Location",
                ["Head", "Chest", "Abdomen", "Back", "Arm", "Leg",
                 "Multiple Locations", "Not Applicable"],
                help="Not an input of the AI model. It is used by the clinical safety "
                     "rules (a head injury is never lower than Level 3).",
            )
            registration_gender = st.selectbox(
                "Registration Gender",
                ["Female", "Male", "Other", "Prefer not to say"],
            )

        st.divider()
        section("🚨 Critical Signs (Red Flags)",
                "Not inputs of the AI model. The clinical safety rules use them to catch life-threatening cases")

        rf1, rf2, rf3, rf4 = st.columns(4)
        with rf1:
            consciousness = st.selectbox("Consciousness", CONSCIOUSNESS_OPTIONS)
        with rf2:
            breathing = st.selectbox("Breathing", BREATHING_OPTIONS)
        with rf3:
            seizure = st.selectbox("Seizure", YES_NO_OPTIONS)
        with rf4:
            severe_bleeding = st.selectbox("Severe Bleeding", YES_NO_OPTIONS)

        st.divider()
        section("🩺 Clinical and Arrival Information",
                "Fields are generated from feature_schema.json")

        feature_values = {}
        input_columns = st.columns(2)

        for index, (feature, details) in enumerate(schema.items()):
            field_type = details.get("type")

            if feature == "age_group":
                continue

            current_column = input_columns[index % 2]

            with current_column:
                if field_type == "numeric":
                    default_value = float(details.get("default", 0.0))
                    feature_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=default_value,
                        min_value=0.0,
                        step=0.1,
                        key=f"feature_{feature}",
                    )
                elif field_type == "categorical":
                    options = details.get("options", [])
                    if options:
                        feature_values[feature] = st.selectbox(
                            feature.replace("_", " ").title(),
                            options,
                            key=f"feature_{feature}",
                        )

        age = feature_values.get("age", 48.0)
        feature_values["age_group"] = calculate_age_group(age)

        st.info(f"Age group automatically determined: **{feature_values['age_group']}**")
        st.divider()

        submitted = st.form_submit_button("🔍 Predict Triage Level", use_container_width=True)

    if submitted:

        if not patient_name.strip():
            st.error("Please enter patient name.")

        elif not patient_code.strip():
            st.error("Please enter Patient ID.")

        else:
            try:
                model_input = pd.DataFrame(
                    [{feature: feature_values[feature] for feature in schema.keys()}],
                    columns=list(schema.keys()),
                )

                prediction = model.predict(model_input)[0]
                probabilities = model.predict_proba(model_input)[0]
                classes = model.classes_

                confidence = float(np.max(probabilities))
                model_level = safe_json_value(prediction)
                model_description = get_triage_description(prediction)

                red_flags = {
                    "consciousness": consciousness,
                    "breathing": breathing,
                    "seizure": seizure,
                    "severe_bleeding": severe_bleeding,
                }

                final_level, rule_note = apply_safety_rules(prediction, injury_location, red_flags)
                rule_applied = rule_note is not None
                rule_reasons = (
                    [reason for _, reason in evaluate_safety_rules(injury_location, red_flags)]
                    if rule_applied else []
                )

                predicted_description = get_triage_description(final_level)
                needs_review = (confidence < confidence_threshold) or rule_applied

                # Probability mass of levels LESS urgent than the final level moves to the final level
                adjusted_probs = [float(p) for p in probabilities]
                final_confidence = confidence

                if rule_applied:
                    try:
                        class_levels = [int(float(c)) for c in classes]
                        if int(final_level) in class_levels:
                            moved = sum(p for p, lvl in zip(adjusted_probs, class_levels) if lvl > final_level)
                            adjusted_probs = [
                                0.0 if lvl > final_level else p
                                for p, lvl in zip(adjusted_probs, class_levels)
                            ]
                            final_index = class_levels.index(int(final_level))
                            adjusted_probs[final_index] += moved
                            final_confidence = adjusted_probs[final_index]
                    except (ValueError, TypeError):
                        adjusted_probs = [float(p) for p in probabilities]

                probability_data = pd.DataFrame({
                    "Triage Level": [str(c) for c in classes],
                    "Probability": [float(p) for p in probabilities],
                    "After Safety Rule": adjusted_probs,
                })

                try:
                    explanation = explain_prediction(model, schema, feature_values, prediction)
                except Exception:
                    explanation = []

                st.session_state["latest_prediction"] = {
                    "patient_name": patient_name,
                    "patient_code": patient_code.strip(),
                    "registration_gender": registration_gender,
                    "accident_type": accident_type,
                    "injury_location": injury_location,
                    "predicted_triage": safe_json_value(final_level),
                    "triage_description": predicted_description,
                    "model_triage": model_level,
                    "model_triage_description": model_description,
                    "safety_rule_applied": rule_applied,
                    "safety_rule_note": rule_note,
                    "red_flags": red_flags,
                    "safety_rule_reasons": rule_reasons,
                    "final_confidence": final_confidence,
                    "confidence": confidence,
                    "confidence_threshold": confidence_threshold,
                    "needs_doctor_review": needs_review,
                    "probabilities": probability_data.to_dict(orient="records"),
                    "features": safe_json_value(feature_values),
                    "explanation": explanation,
                }

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    result = st.session_state.get("latest_prediction")

    if result:

        st.divider()
        st.title("📊 AI Prediction Result")

        st.write(f"**Patient:** {result['patient_name']}  |  **Patient ID:** {result['patient_code']}")

        level_key = str(result["predicted_triage"])
        level_color = TRIAGE_COLORS.get(level_key, TEAL)

        c1, c2, c3 = st.columns(3)
        with c1: kpi_card("Predicted Triage Level", level_key, "🚦", level_color,
                          "Raised by safety rule" if result.get("safety_rule_applied") else "Model output")
        if result.get("safety_rule_applied"):
            with c2: kpi_card("Final Confidence", f"{result.get('final_confidence', result['confidence']) * 100:.2f}%",
                              "🎯", "#7C3AED", f"Model alone: {result['confidence'] * 100:.1f}%")
        else:
            with c2: kpi_card("AI Confidence", f"{result['confidence'] * 100:.2f}%", "🎯", "#7C3AED",
                              f"Threshold {result['confidence_threshold'] * 100:.0f}%")
        with c3: kpi_card("Triage Category", result["triage_description"], "🏷️", level_color, "Clinical class")

        st.write("")

        if result.get("safety_rule_applied"):
            st.error(
                f"🛡️ Clinical safety rule applied: {result['safety_rule_note']} "
                "Doctor review is recommended."
            )

        if (result["needs_doctor_review"] and result["confidence"] < result["confidence_threshold"]
                and not result.get("safety_rule_applied")):
            st.warning("⚠️ AI confidence is below the selected threshold. Doctor review is recommended.")
        elif result["needs_doctor_review"]:
            pass
        else:
            st.success("AI confidence is above the selected threshold. This is not a substitute for clinical review.")

        g1, g2 = st.columns([1, 1.6])

        with g1:
            if result.get("safety_rule_applied"):
                final_conf = result.get("final_confidence", result["confidence"])
                section("🎯 Final Confidence",
                        f"After safety rules. The model alone was {result['confidence'] * 100:.1f}% confident")
                show(confidence_gauge(final_conf, result["confidence_threshold"]))
            else:
                section("🎯 AI Model Confidence", "White line = selected threshold")
                show(confidence_gauge(result["confidence"], result["confidence_threshold"]))

        probability_df = pd.DataFrame(result["probabilities"])

        with g2:
            if result.get("safety_rule_applied") and "After Safety Rule" in probability_df.columns:
                section("📊 Probability Distribution",
                        "Grey = AI model alone. Teal = after the safety rules moved the level up")
                show(probability_compare_chart(probability_df))
            else:
                section("📊 Probability Distribution", "Model probability for each triage level")
                show(probability_chart(probability_df))

        with st.expander("View probability table"):
            st.dataframe(probability_df, use_container_width=True, hide_index=True)

        st.divider()
        if result.get("safety_rule_applied"):
            section("🛡️ How the final level was decided",
                    "AI model result, then clinical safety rules, then the final level")
            show_decision_path(result)

        show_explanation(
            result.get("explanation", []),
            result.get("model_triage_description", result["triage_description"]),
            rule_applied=result.get("safety_rule_applied", False),
        )

        st.divider()
        section("👨‍⚕️ Doctor Assignment", "Save this assessment and auto-assign an available doctor")

        if st.button("Assign Patient and Save Assessment",
                     use_container_width=True, key="assign_patient_button"):

            patient_data = {
                "patient_name": result["patient_name"],
                "patient_code": result["patient_code"],
                "registration_gender": result["registration_gender"],
                "accident_type": result["accident_type"],
                "injury_location": result["injury_location"],
                "predicted_triage": result["predicted_triage"],
                "triage_description": result["triage_description"],
                "confidence": result["confidence"],
                "confidence_threshold": result["confidence_threshold"],
                "needs_doctor_review": result["needs_doctor_review"],
                "probabilities": result["probabilities"],
                "features": result["features"],
                "top_factors": result.get("explanation", [])[:5],
                "model_triage": result.get("model_triage"),
                "safety_rule_applied": result.get("safety_rule_applied", False),
                "safety_rule_note": result.get("safety_rule_note"),
                "red_flags": result.get("red_flags"),
                "safety_rule_reasons": result.get("safety_rule_reasons"),
            }

            with st.spinner("Saving assessment and assigning doctor..."):
                success, doctor_name = assign_patient_to_doctor(result["patient_code"], patient_data)

            if success:
                st.success("Patient assessment saved successfully!")
                if doctor_name != "Not assigned":
                    st.info(f"Assigned Doctor: {doctor_name} (least busy available doctor)")
                elif _to_level(patient_data.get("predicted_triage")) in (1, 2):
                    st.error(
                        "🚨 No doctor is available right now. This CRITICAL patient was saved as "
                        "UNASSIGNED and is highlighted to all approved doctors and on the admin dashboard."
                    )
                else:
                    st.warning("No approved and available doctor was found.")
            else:
                st.error("Assessment could not be saved. Check your Supabase connection and table permissions.")

        st.caption("Academic prototype only. Predictions must be reviewed by qualified medical professionals.")


# ==========================================
# 10B. EXPLAINABLE AI (why did the model predict this?)
# ==========================================

def explain_prediction(model, schema, feature_values, predicted_class, top_n=8):
    """
    Model-agnostic local explanation (what-if / occlusion method).

    For every input feature we replace the patient's value with a typical
    value (numeric -> schema default, categorical -> average over all options)
    and measure how much the probability of the predicted class changes.

        impact > 0  : this feature pushed the model TOWARDS the predicted level
        impact < 0  : this feature pushed the model AWAY from the predicted level

    Works with any scikit-learn style model / pipeline, no extra library needed.
    """
    columns = list(schema.keys())
    base_row = {f: feature_values[f] for f in columns}

    classes = list(model.classes_)
    idx = classes.index(predicted_class)

    base_input = pd.DataFrame([base_row], columns=columns)
    base_prob = float(model.predict_proba(base_input)[0][idx])

    rows, owners = [], []

    for feature, details in schema.items():

        if feature == "age_group":
            continue

        if details.get("type") == "categorical":
            candidates = details.get("options", [])
        else:
            candidates = [float(details.get("default", 0.0))]

        for value in candidates:
            row = dict(base_row)
            row[feature] = value

            if feature == "age" and "age_group" in row:
                row["age_group"] = calculate_age_group(float(value))

            rows.append(row)
            owners.append(feature)

    if not rows:
        return []

    probs = model.predict_proba(pd.DataFrame(rows, columns=columns))[:, idx]

    grouped = {}
    for feature, prob in zip(owners, probs):
        grouped.setdefault(feature, []).append(float(prob))

    explanation = []
    for feature, values in grouped.items():
        explanation.append({
            "feature": feature,
            "value": safe_json_value(feature_values[feature]),
            "impact": float(base_prob - np.mean(values)),
        })

    explanation.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return explanation[:top_n]


def impact_chart(explanation):
    df = pd.DataFrame(explanation)
    df["Label"] = (
        df["feature"].str.replace("_", " ").str.title()
        + " = " + df["value"].astype(str)
    )
    df["Impact"] = df["impact"] * 100
    df = df.sort_values("Impact")

    fig = go.Figure(go.Bar(
        x=df["Impact"],
        y=df["Label"],
        orientation="h",
        marker=dict(color=["#14B8A6" if v >= 0 else "#EF4444" for v in df["Impact"]]),
        text=[f"{v:+.1f}%" for v in df["Impact"]],
        textposition="outside",
        cliponaxis=False,
    ))
    fig.update_xaxes(
        title="Change in probability of the predicted level (percentage points)",
        gridcolor="rgba(255,255,255,0.08)",
        zeroline=True, zerolinecolor="rgba(255,255,255,0.5)",
    )
    fig.update_layout(showlegend=False, yaxis_title=None)
    return _style(fig, height=max(300, 40 * len(df) + 80))


def show_decision_path(result):
    """AI model result -> safety rules -> final level (shown only when a rule fired)."""

    def key_of(value):
        try:
            return str(int(float(value)))
        except (ValueError, TypeError):
            return str(value)

    model_key = key_of(result.get("model_triage"))
    final_key = key_of(result["predicted_triage"])

    reasons = result.get("safety_rule_reasons") or []
    chips = "".join(
        f'<span class="pill" style="background:rgba(220,38,38,.25);border-color:#DC2626;">{r}</span>'
        for r in reasons
    )

    model_color = TRIAGE_COLORS.get(model_key, "#64748B")
    final_color = TRIAGE_COLORS.get(final_key, "#64748B")

    st.markdown(
        '<div style="display:flex;gap:14px;align-items:stretch;flex-wrap:wrap;">'
        f'<div class="kpi" style="--accent:{model_color};flex:1;min-width:210px;">'
        '<div><div class="kpi-label">1. AI model predicted</div>'
        f'<div class="kpi-value" style="font-size:20px;">{TRIAGE_LABELS.get(model_key, model_key)}</div>'
        f'<div class="kpi-sub">{result["confidence"] * 100:.1f}% model confidence</div></div></div>'
        '<div style="align-self:center;font-size:26px;color:#94A3B8;">➜</div>'
        '<div class="kpi" style="--accent:#DC2626;flex:1.6;min-width:260px;">'
        '<div><div class="kpi-label">2. Safety rules fired</div>'
        f'<div style="margin-top:6px;">{chips}</div></div></div>'
        '<div style="align-self:center;font-size:26px;color:#94A3B8;">➜</div>'
        f'<div class="kpi" style="--accent:{final_color};flex:1;min-width:210px;">'
        '<div><div class="kpi-label">3. Final level</div>'
        f'<div class="kpi-value" style="font-size:20px;">{TRIAGE_LABELS.get(final_key, final_key)}</div>'
        '<div class="kpi-sub">Used for doctor assignment</div></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.write("")


def show_explanation(explanation, triage_description, rule_applied=False):

    if rule_applied:
        section("🧠 What the AI model thought (before safety rules)",
                f"Why the model alone predicted {triage_description}. "
                "The final level above was raised by the clinical safety rules.")
    else:
        section("🧠 Why did the AI predict this?",
                "Top factors compared with a typical patient (what-if analysis)")

    if not explanation:
        st.info("Explanation is not available for this prediction.")
        return

    show(impact_chart(explanation))

    pushing_up = [e for e in explanation if e["impact"] > 0]
    pushing_down = [e for e in explanation if e["impact"] < 0]

    def readable(item):
        return f"**{item['feature'].replace('_', ' ')}** ({item['value']})"

    if pushing_up:
        st.markdown(
            f"🟢 Strongest factor supporting **{triage_description}**: {readable(pushing_up[0])}"
        )
    if pushing_down:
        st.markdown(
            f"🔴 Strongest factor against it: {readable(pushing_down[0])}"
        )

    st.caption(
        "Green bars push the model towards the predicted level, red bars push it away. "
        "This is a model explanation, not medical evidence."
    )


# ==========================================
# 10C. ANALYTICS PAGE
# ==========================================

STATUS_NAMES = {"pending": "Pending", "under_review": "Under Review", "reviewed": "Reviewed"}


def _clean_level(value):
    if value is None:
        return None
    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value)


def show_analytics():

    st.title("📈 Analytics")
    st.caption("Explore triage patterns, doctor workload and AI behaviour.")

    try:
        client = get_database()
        patients = (
            client.table("patient_assignments").select("*")
            .order("created_at", desc=True).execute().data or []
        )
        doctors = client.table("doctors").select("*").execute().data or []
    except Exception as e:
        st.error(f"Unable to load analytics data: {e}")
        return

    if not patients:
        st.info("No assessments yet. Save a few patient assessments to see analytics.")
        return

    doctor_names = {d["id"]: d.get("full_name", "Doctor") for d in doctors}

    rows = []
    for p in patients:
        data = _patient_data(p)
        level = _clean_level(data.get("predicted_triage"))
        confidence = data.get("confidence")

        rows.append({
            "Patient ID": p.get("patient_code"),
            "Created": p.get("created_at"),
            "Triage": TRIAGE_LABELS.get(level, "Unknown"),
            "Confidence": confidence * 100 if isinstance(confidence, (int, float)) else None,
            "Needs Review": bool(data.get("needs_doctor_review")),
            "Accident Type": data.get("accident_type") or "Unknown",
            "Injury Location": data.get("injury_location") or "Unknown",
            "Gender": data.get("registration_gender") or "Unknown",
            "Review Status": STATUS_NAMES.get(
                (p.get("review_status") or "pending").lower(), "Pending"
            ),
            "Doctor": doctor_names.get(p.get("assigned_doctor"), "Not assigned"),
        })

    df = pd.DataFrame(rows)

    # Times are stored in UTC, show them in Indian time
    df["Created"] = pd.to_datetime(df["Created"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    df["Date"] = df["Created"].dt.date
    df["Hour"] = df["Created"].dt.hour

    # ---------- filters ----------
    section("🎛️ Filters", "Charts, KPIs, table and CSV export follow these filters")

    f1, f2, f3 = st.columns(3)

    with f1:
        valid_dates = df["Date"].dropna()
        if len(valid_dates):
            picked = st.date_input(
                "Date range",
                value=(valid_dates.min(), valid_dates.max()),
                key="analytics_dates",
            )
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                df = df[(df["Date"] >= picked[0]) & (df["Date"] <= picked[1])]

    with f2:
        triage_options = [t for t in list(TRIAGE_LABELS.values()) + ["Unknown"] if t in set(df["Triage"])]
        chosen_triage = st.multiselect("Triage level", triage_options, default=triage_options,
                                       key="analytics_triage")
        df = df[df["Triage"].isin(chosen_triage)]

    with f3:
        doctor_options = sorted(df["Doctor"].unique())
        chosen_doctors = st.multiselect("Doctor", doctor_options, default=doctor_options,
                                        key="analytics_doctor")
        df = df[df["Doctor"].isin(chosen_doctors)]

    if df.empty:
        st.warning("No records match the selected filters.")
        return

    st.write("")

    # ---------- KPIs ----------
    critical_share = df["Triage"].isin([TRIAGE_LABELS["1"], TRIAGE_LABELS["2"]]).mean() * 100
    avg_conf = df["Confidence"].mean()
    flagged = df["Needs Review"].mean() * 100

    k = st.columns(4)
    with k[0]: kpi_card("Records", len(df), "📋", TEAL, f"{df['Patient ID'].nunique()} unique patients")
    with k[1]: kpi_card("Critical Share", f"{critical_share:.0f}%", "🚨", "#DC2626", "Level 1 and 2")
    with k[2]: kpi_card("Avg AI Confidence", f"{avg_conf:.1f}%" if pd.notna(avg_conf) else "—", "🎯", "#7C3AED", "Across predictions")
    with k[3]: kpi_card("Flagged for Review", f"{flagged:.0f}%", "⚠️", "#F59E0B", "Below confidence threshold")

    st.write("")

    ordered_levels = [v for v in TRIAGE_LABELS.values() if v in set(df["Triage"])]
    if "Unknown" in set(df["Triage"]):
        ordered_levels.append("Unknown")

    # ---------- row 1 ----------
    left, right = st.columns([1.3, 1])

    with left:
        section("🔥 Accident Type vs Triage Level", "Which visit types lead to severe cases?")
        heat = (df.groupby(["Accident Type", "Triage"]).size()
                .unstack(fill_value=0).reindex(columns=ordered_levels, fill_value=0))
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=list(heat.columns), y=list(heat.index),
            colorscale=[[0, "rgba(255,255,255,0.04)"], [1, "#14B8A6"]],
            texttemplate="%{z}", showscale=False, xgap=3, ygap=3,
        ))
        show(_style(fig, height=330))

    with right:
        section("🦴 Injury Location", "Where patients are injured")
        loc = df["Injury Location"].value_counts().sort_values().reset_index()
        loc.columns = ["Location", "Patients"]
        fig = px.bar(loc, x="Patients", y="Location", orientation="h", text="Patients")
        fig.update_traces(marker_color=BLUE, marker_line_width=0, textposition="outside")
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)")
        show(_style(fig, height=330))

    # ---------- row 2 ----------
    left, right = st.columns(2)

    with left:
        section("🕒 Arrival Pattern by Hour", "Busiest hours of the day (Indian time)")
        hourly = (df["Hour"].dropna().astype(int).value_counts()
                  .reindex(range(24), fill_value=0).sort_index())
        peak = hourly.idxmax()
        fig = go.Figure(go.Bar(
            x=[f"{h:02d}:00" for h in hourly.index], y=hourly.values,
            marker_color=["#F59E0B" if h == peak else TEAL for h in hourly.index],
        ))
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        show(_style(fig, height=320))
        st.caption(f"Peak hour: {peak:02d}:00")

    with right:
        section("👨‍⚕️ Doctor Workload", "Assessments per doctor by review status")
        workload = df.groupby(["Doctor", "Review Status"]).size().reset_index(name="Assessments")
        fig = px.bar(workload, x="Doctor", y="Assessments", color="Review Status",
                     color_discrete_map=STATUS_COLORS, barmode="stack")
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        show(_style(fig, height=320))

    # ---------- row 3 ----------
    section("🎯 AI Confidence by Triage Level", "How sure is the model for each severity level?")
    conf_df = df.dropna(subset=["Confidence"])
    if len(conf_df):
        fig = px.box(conf_df, x="Triage", y="Confidence", color="Triage",
                     category_orders={"Triage": ordered_levels},
                     color_discrete_map={TRIAGE_LABELS[k]: TRIAGE_COLORS[k] for k in TRIAGE_LABELS})
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Confidence (%)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        show(_style(fig, height=320))
    else:
        st.info("No confidence data available.")

    st.divider()

    # ---------- table + export ----------
    section("🗂️ Filtered Records", "Patient names are not included in this export")

    export_df = df.drop(columns=["Date", "Hour"]).copy()
    export_df["Created"] = export_df["Created"].dt.strftime("%Y-%m-%d %H:%M")
    export_df["Confidence"] = export_df["Confidence"].round(1)

    st.dataframe(export_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="intellicare_analytics.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ==========================================
# 10D. ADMIN LOGIN (security)
# ==========================================

ADMIN_TIMEOUT_SECONDS = 30 * 60      # auto logout after 30 minutes of inactivity
ADMIN_MAX_ATTEMPTS = 5               # wrong passwords before temporary lock
ADMIN_LOCKOUT_SECONDS = 60


def _admin_credentials():
    """Read admin credentials from .streamlit/secrets.toml or environment variables."""
    username, password = None, None

    try:
        username = st.secrets.get("ADMIN_USERNAME")
        password = st.secrets.get("ADMIN_PASSWORD")
    except Exception:
        pass

    username = username or os.environ.get("ADMIN_USERNAME")
    password = password or os.environ.get("ADMIN_PASSWORD")

    return username, password


def admin_logout():
    for key in ["admin_logged_in", "admin_last_active"]:
        st.session_state.pop(key, None)


def admin_is_logged_in():
    """True if an admin session exists and has not timed out."""
    if not st.session_state.get("admin_logged_in"):
        return False

    last_active = st.session_state.get("admin_last_active", 0)

    if time.time() - last_active > ADMIN_TIMEOUT_SECONDS:
        admin_logout()
        st.session_state["admin_expired"] = True
        return False

    st.session_state["admin_last_active"] = time.time()
    return True


def admin_login_form(form_key):

    username, password = _admin_credentials()

    if not username or not password:
        st.error(
            "Admin login is not configured. Add ADMIN_USERNAME and "
            "ADMIN_PASSWORD to .streamlit/secrets.toml"
        )
        return

    remaining = int(st.session_state.get("admin_locked_until", 0) - time.time())

    if remaining > 0:
        st.error(f"Too many failed attempts. Try again in {remaining} seconds.")
        return

    if st.session_state.pop("admin_expired", False):
        st.warning("Session expired after 30 minutes of inactivity. Please sign in again.")

    with st.form(form_key):
        entered_user = st.text_input("Admin Username")
        entered_pass = st.text_input("Admin Password", type="password")
        submitted = st.form_submit_button("🔐 Sign in", use_container_width=True)

    if submitted:

        user_ok = hmac.compare_digest(entered_user.encode(), str(username).encode())
        pass_ok = hmac.compare_digest(entered_pass.encode(), str(password).encode())

        if user_ok and pass_ok:
            st.session_state["admin_logged_in"] = True
            st.session_state["admin_last_active"] = time.time()
            st.session_state["admin_failed_attempts"] = 0
            st.rerun()

        else:
            attempts = st.session_state.get("admin_failed_attempts", 0) + 1
            st.session_state["admin_failed_attempts"] = attempts

            if attempts >= ADMIN_MAX_ATTEMPTS:
                st.session_state["admin_locked_until"] = time.time() + ADMIN_LOCKOUT_SECONDS
                st.session_state["admin_failed_attempts"] = 0
                st.error("Too many failed attempts. Login is locked for 60 seconds.")
            else:
                st.error(f"Incorrect username or password. ({ADMIN_MAX_ATTEMPTS - attempts} attempts left)")


def require_admin():
    """Gate for admin-only pages. Returns True when the admin is signed in."""
    if admin_is_logged_in():
        return True

    st.markdown(
        '<div class="hero"><h1>🔐 Admin Login</h1>'
        '<p>This page is restricted to hospital administrators</p>'
        '<span class="pill">🛡️ Protected area</span>'
        '<span class="pill">⏱️ Auto logout after 30 min</span></div>',
        unsafe_allow_html=True,
    )

    _, middle, _ = st.columns([1, 1.6, 1])
    with middle:
        admin_login_form("admin_login_form")

    return False


def require_staff():
    """Gate for Patient Assessment: admin OR an approved doctor."""
    if admin_is_logged_in() or st.session_state.get("doctor_approved"):
        return True

    st.markdown(
        '<div class="hero"><h1>🔒 Login Required</h1>'
        '<p>Patient assessment is available to hospital staff only</p>'
        '<span class="pill">👨‍⚕️ Approved doctors: sign in via Doctor Portal</span>'
        '<span class="pill">🔐 Admins: sign in below</span></div>',
        unsafe_allow_html=True,
    )

    _, middle, _ = st.columns([1, 1.6, 1])
    with middle:
        admin_login_form("staff_admin_login_form")

    return False


# ==========================================
# 10F. PATIENT ASSIGNMENTS (admin can assign / reassign)
# ==========================================

def show_patient_assignments():

    st.title("🔀 Patient Assignments")
    st.caption("Assign unassigned patients, or move a patient to a different doctor.")

    flash = st.session_state.pop("assign_flash", None)
    if flash:
        st.success(flash)

    try:
        client = get_database()
        rows = (
            client.table("patient_assignments")
            .select("id, patient_code, assigned_doctor, review_status, created_at, patient_data")
            .order("created_at", desc=False)
            .execute().data or []
        )
        doctors = (
            client.table("doctors")
            .select("id, full_name, approval_status, availability")
            .execute().data or []
        )
    except Exception as e:
        st.error(f"Unable to load assignments: {e}")
        return

    approved = [d for d in doctors if (d.get("approval_status") or "").lower() == "approved"]

    if not approved:
        st.warning("There are no approved doctors yet. Approve a doctor in Admin Doctor Management.")
        return

    doctor_by_id = {d["id"]: d for d in doctors}
    approved_ids = [d["id"] for d in approved]

    try:
        load = _doctor_workloads(client, approved_ids)
    except Exception:
        load = {}

    def doctor_option_label(doctor_id):
        if doctor_id is None:
            return "— Unassigned —"
        doctor = doctor_by_id.get(doctor_id, {})
        state = "🟢 available" if (doctor.get("availability") or "").lower() == "available" else "⚪ unavailable"
        note = "" if doctor_id in approved_ids else " · not approved"
        return f"{doctor_label(doctor.get('full_name'))} · {state} · load {load.get(doctor_id, 0)}{note}"

    # ---------- filters ----------
    f1, f2 = st.columns(2)
    with f1:
        only_unassigned = st.checkbox("Show only unassigned patients", key="assign_only_unassigned")
    with f2:
        include_reviewed = st.checkbox("Include reviewed cases", key="assign_include_reviewed")

    shown = []
    for row in rows:
        status = (row.get("review_status") or "pending").lower()
        if status == "reviewed" and not include_reviewed:
            continue
        if only_unassigned and row.get("assigned_doctor"):
            continue
        shown.append(row)

    # unassigned first, then most urgent, then longest waiting
    shown.sort(key=lambda r: (
        bool(r.get("assigned_doctor")),
        _to_level(_patient_data(r).get("predicted_triage")) or 9,
        str(r.get("created_at")),
    ))

    unassigned_total = sum(1 for r in shown if not r.get("assigned_doctor"))

    k = st.columns(3)
    with k[0]: kpi_card("Cases Shown", len(shown), "📋", TEAL, "After filters")
    with k[1]: kpi_card("Unassigned", unassigned_total, "⚠️", "#DC2626", "No doctor yet")
    with k[2]: kpi_card("Approved Doctors", len(approved), "👨‍⚕️", BLUE, "Can receive patients")

    st.write("")

    if not shown:
        st.info("No cases match the filters.")
        return

    if len(shown) > 40:
        st.caption(f"Showing the first 40 of {len(shown)} cases.")

    for row in shown[:40]:

        current = row.get("assigned_doctor")
        status = (row.get("review_status") or "pending").lower()
        level = _to_level(_patient_data(row).get("predicted_triage"))
        code = row.get("patient_code")

        options = [None] + approved_ids
        if current and current not in options:
            options.append(current)

        with st.container(border=True):

            c1, c2, c3 = st.columns([2.2, 3, 1])

            with c1:
                st.markdown(f"**{code}**")
                st.caption(
                    f"{TRIAGE_LABELS.get(str(level), 'Level unknown')} · "
                    f"{STATUS_NAMES.get(status, status)} · {_waiting_text(row.get('created_at'))}"
                )

            with c2:
                choice = st.selectbox(
                    "Assigned doctor",
                    options,
                    index=options.index(current) if current in options else 0,
                    format_func=doctor_option_label,
                    key=f"reassign_{row['id']}",
                    label_visibility="collapsed",
                )

            with c3:
                clicked = st.button(
                    "Reassign",
                    key=f"reassign_btn_{row['id']}",
                    use_container_width=True,
                    disabled=(choice == current),
                )

            if clicked:

                payload = {"assigned_doctor": choice}

                # a new doctor has not started the review yet
                if status == "under_review":
                    payload["review_status"] = "pending"

                try:
                    result = (
                        client.table("patient_assignments")
                        .update(payload)
                        .eq("id", row["id"])
                        .execute()
                    )

                    if result.data:
                        target = "Unassigned" if choice is None else doctor_label(
                            doctor_by_id.get(choice, {}).get("full_name")
                        )
                        st.session_state["assign_flash"] = f"Patient {code} is now assigned to: {target}."
                        st.rerun()
                    else:
                        st.error("Nothing was updated. Please try again.")

                except Exception as e:
                    st.error(f"Reassignment failed: {e}")


# ==========================================
# 11. MAIN NAVIGATION
# ==========================================

st.sidebar.title(f"{APP_ICON} {APP_NAME}")
st.sidebar.caption("Clinical Decision Support System")
st.sidebar.divider()

selected_page = st.sidebar.radio(
    "Navigation",
    [
        "Main Admin Dashboard",
        "Patient Assessment",
        "Analytics",
        "Patient Assignments",
        "Doctor Portal",
        "Admin Doctor Management",
    ],
)

st.sidebar.divider()

if admin_is_logged_in():
    st.sidebar.success("🔐 Admin signed in")
    if st.sidebar.button("🚪 Admin Logout", key="admin_logout_btn", use_container_width=True):
        admin_logout()
        st.rerun()
    st.sidebar.divider()

st.sidebar.caption(f"{APP_NAME} | Academic Project")


# ==========================================
# 12. PAGE ROUTING
# ==========================================

if selected_page == "Main Admin Dashboard":
    if require_admin():
        show_main_dashboard()

elif selected_page == "Patient Assessment":
    if require_staff():
        show_patient_assessment()

elif selected_page == "Analytics":
    if require_admin():
        show_analytics()

elif selected_page == "Patient Assignments":
    if require_admin():
        show_patient_assignments()

elif selected_page == "Doctor Portal":
    doctor_portal()

elif selected_page == "Admin Doctor Management":
    if require_admin():
        show_doctor_management()


# ==========================================
# 13. FOOTER
# ==========================================

st.markdown(f"""
<div class="footer-text">
    {APP_NAME} | AI-Powered Smart Healthcare Platform
    <br>
    For academic demonstration only. Not for independent clinical decisions.
</div>
""", unsafe_allow_html=True)