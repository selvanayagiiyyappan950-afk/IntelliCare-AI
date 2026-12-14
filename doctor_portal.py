import re
from datetime import datetime, timezone
from html import escape as html_escape

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from supabase_client import get_auth_client


# ==========================================
# 0. UI HELPERS (CSS comes from app.py -> apply_theme())
# ==========================================

TRIAGE_COLORS = {"1": "#DC2626", "2": "#EA580C", "3": "#F59E0B", "4": "#16A34A", "5": "#2563EB"}
TRIAGE_LABELS = {
    "1": "L1 Immediate", "2": "L2 Emergent", "3": "L3 Urgent",
    "4": "L4 Less Urgent", "5": "L5 Non-Urgent",
}
STATUS_COLORS = {"Pending": "#F59E0B", "Under Review": "#3B82F6", "Reviewed": "#22C55E"}
STATUS_ICONS = {"pending": "🟡 Pending", "under_review": "🔵 Under Review", "reviewed": "🟢 Reviewed"}


def _kpi(label, value, icon, color, sub=""):
    st.markdown(
        f'<div class="kpi" style="--accent:{color}">'
        f'<div class="kpi-icon">{icon}</div>'
        f'<div><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div></div>',
        unsafe_allow_html=True,
    )


def _section(title, subtitle=""):
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def _plot_style(fig, height=300):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1"),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def _show(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _donut(labels, values, colors, center):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.68, sort=False, textinfo="percent",
        marker=dict(colors=colors, line=dict(color="#0B1F3A", width=3)),
    ))
    fig.add_annotation(text=center, x=0.5, y=0.5, showarrow=False,
                       font=dict(size=22, color="#F8FAFC", family="Inter"))
    return _plot_style(fig)


def _triage_bar(counts):
    df = pd.DataFrame([
        {"Level": TRIAGE_LABELS[k], "Patients": counts.get(k, 0)} for k in TRIAGE_LABELS
    ])
    fig = px.bar(df, x="Level", y="Patients", color="Level", text="Patients",
                 color_discrete_map={TRIAGE_LABELS[k]: TRIAGE_COLORS[k] for k in TRIAGE_LABELS})
    fig.update_traces(marker_line_width=0, textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, bargap=0.35)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return _plot_style(fig)


def _doctor_label(name):
    clean = str(name or "Doctor").strip()
    if clean.lower().startswith("dr.") or clean.lower().startswith("dr "):
        clean = clean[3:].strip()
    return f"Dr. {clean}"


def _pdata(record):
    data = record.get("patient_data")
    return data if isinstance(data, dict) else {}


def _level(record):
    value = _pdata(record).get("predicted_triage")
    if value is None:
        return None
    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value)


def _badge(text, color):
    return (
        f'<span style="background:{color};color:#fff;padding:3px 12px;border-radius:999px;'
        f'font-size:12px;font-weight:600;margin-right:6px;">{text}</span>'
    )


def _assessment_summary(record):
    """Readable summary on top of the raw JSON."""
    data = _pdata(record)
    if not data:
        return

    level = _level(record)
    badges = ""
    if level:
        badges += _badge(TRIAGE_LABELS.get(level, f"Level {level}"), TRIAGE_COLORS.get(level, "#64748B"))
    if isinstance(data.get("confidence"), (int, float)):
        badges += _badge(f"🎯 {data['confidence'] * 100:.1f}% confidence", "#7C3AED")
    if data.get("needs_doctor_review"):
        badges += _badge("⚠️ Review recommended", "#B45309")
    try:
        final_value = record.get("final_triage")
        if final_value is not None:
            final_key = str(int(float(final_value)))
            badges += _badge(f"🩺 Doctor final: {TRIAGE_LABELS.get(final_key, final_key)}", "#0F766E")
    except (ValueError, TypeError):
        pass
    if badges:
        st.markdown(badges, unsafe_allow_html=True)

    details = []
    if data.get("patient_name"):
        details.append(f"**Name:** {data['patient_name']}")
    if data.get("accident_type"):
        details.append(f"**Visit type:** {data['accident_type']}")
    if data.get("injury_location"):
        details.append(f"**Injury:** {data['injury_location']}")
    if data.get("registration_gender"):
        details.append(f"**Gender:** {data['registration_gender']}")
    if details:
        st.write("  |  ".join(details))

    flags = data.get("red_flags")
    if isinstance(flags, dict):
        active = []
        if flags.get("consciousness") in ("Unconscious", "Responds to pain only"):
            active.append(flags["consciousness"])
        if flags.get("breathing") == "Abnormal":
            active.append("Abnormal breathing")
        elif flags.get("breathing") == "Not breathing":
            active.append("Not breathing")
        if flags.get("seizure") == "Yes":
            active.append("Seizure")
        if flags.get("severe_bleeding") == "Yes":
            active.append("Severe bleeding")
        if active:
            st.markdown(
                "🚨 " + "".join(_badge(item, "#B91C1C") for item in active),
                unsafe_allow_html=True,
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


def _alert_html(record, assigned_to_me):
    level = _level(record)
    css = "alert-critical" if level == "1" else "alert-urgent"
    label = "CRITICAL" if level == "1" else "EMERGENT"
    code = html_escape(str(record.get("patient_code")))
    owner = "Assigned to you" if assigned_to_me else "⚠️ UNASSIGNED: no doctor was available"
    return (
        f'<div class="{css}"><span class="alert-title">🚨 {label}: Patient {code} '
        f'({TRIAGE_LABELS.get(level, level)}) needs review now</span><br>'
        f'<span style="font-size:13px;">{owner} · {_waiting_text(record.get("created_at"))}</span></div>'
    )


def _finish_case(client, user_id, record, agree_with_ai):
    """One-click finish from an alert banner: status -> reviewed (+ optional AI agreement)."""

    payload = {"review_status": "reviewed"}

    if agree_with_ai:
        level = _level(record)
        if level and level.isdigit():
            payload["final_triage"] = int(level)

    code = record.get("patient_code")

    try:
        result = (
            client.table("patient_assignments")
            .update(payload)
            .eq("id", record["id"])
            .eq("assigned_doctor", user_id)
            .execute()
        )

        if result.data:
            st.session_state["alert_flash"] = (
                f"Patient {code} marked as reviewed"
                + (" (you agreed with the AI)." if agree_with_ai else ".")
            )
            st.rerun()
        else:
            st.error("Could not update this patient. It may have been reassigned to another doctor.")

    except Exception as e:
        if "final_triage" in str(e):
            st.error(
                "The column 'final_triage' is missing in Supabase. Run: "
                "alter table patient_assignments add column final_triage integer;"
            )
        else:
            st.error(f"Could not update this patient: {e}")


@_live(20)
def _critical_alerts_panel(client, user_id):
    """Live alert banners: critical cases assigned to me + unassigned critical cases."""

    alert_flash = st.session_state.pop("alert_flash", None)
    if alert_flash:
        st.success(alert_flash)

    columns = "id, patient_code, assigned_doctor, review_status, created_at, patient_data"

    try:
        mine = (
            client.table("patient_assignments").select(columns)
            .eq("assigned_doctor", user_id).neq("review_status", "reviewed")
            .execute().data or []
        )
        unassigned = (
            client.table("patient_assignments").select(columns)
            .is_("assigned_doctor", "null").neq("review_status", "reviewed")
            .execute().data or []
        )
    except Exception as e:
        st.caption(f"Live alerts unavailable (try refreshing the page): {e}")
        return

    def critical(rows):
        return sorted(
            [r for r in rows if _level(r) in ("1", "2")],
            key=lambda r: (_level(r), str(r.get("created_at"))),
        )

    my_critical = critical(mine)
    open_critical = critical(unassigned)

    for record in my_critical:
        st.markdown(_alert_html(record, True), unsafe_allow_html=True)

        b1, b2, _spacer = st.columns([1.3, 1.9, 3])

        with b1:
            if st.button("✅ Mark reviewed", key=f"done_{record['id']}", use_container_width=True):
                _finish_case(client, user_id, record, agree_with_ai=False)

        with b2:
            if st.button("👍 Agree with AI & finish", key=f"agree_done_{record['id']}",
                         use_container_width=True):
                _finish_case(client, user_id, record, agree_with_ai=True)

    for record in open_critical:
        st.markdown(_alert_html(record, False), unsafe_allow_html=True)

        if st.button(
            f"🙋 Take over patient {record.get('patient_code')}",
            key=f"claim_{record['id']}",
        ):
            try:
                result = (
                    client.table("patient_assignments")
                    .update({"assigned_doctor": user_id})
                    .eq("id", record["id"])
                    .is_("assigned_doctor", "null")
                    .execute()
                )
                if result.data:
                    st.rerun()
                else:
                    st.warning("Another doctor already took this patient.")
            except Exception as e:
                st.error(f"Could not take over this patient: {e}")

    if not my_critical and not open_critical:
        st.caption("✅ No critical cases waiting for you.")

    live_note = "" if hasattr(st, "fragment") else " · upgrade Streamlit (1.37+) for auto refresh"
    st.caption(f"🔄 Live alerts · last checked {datetime.now():%H:%M:%S}{live_note}")

    if not hasattr(st, "fragment"):
        st.button("🔄 Refresh alerts", key="refresh_alerts")


# ==========================================
# 1. PASSWORD STRENGTH
# ==========================================

def check_password_strength(password):

    checks = {
        "At least 8 characters": len(password) >= 8,
        "One uppercase letter": bool(re.search(r"[A-Z]", password)),
        "One lowercase letter": bool(re.search(r"[a-z]", password)),
        "One number": bool(re.search(r"\d", password)),
        "One special character": bool(
            re.search(r'[!@#$%^&*(),.?":{}|<>_\-+=]', password)
        )
    }

    return checks


# ==========================================
# 2. LOGOUT
# ==========================================

def logout():

    for key in [
        "doctor_user",
        "doctor_access_token",
        "doctor_refresh_token",
        "doctor_approved"
    ]:
        st.session_state.pop(key, None)

    st.rerun()


# ==========================================
# 3. DOCTOR PORTAL
# ==========================================

def doctor_portal():

    client = get_auth_client()

    # ==========================================
    # LOGIN / REGISTRATION
    # ==========================================

    if "doctor_user" not in st.session_state:

        st.markdown(
            '<div class="hero"><h1>👨‍⚕️ Doctor Portal</h1>'
            '<p>Secure access for approved clinicians</p>'
            '<span class="pill">🔐 Authenticated access</span>'
            '<span class="pill">✅ Admin approval required</span></div>',
            unsafe_allow_html=True,
        )

        _, middle, _ = st.columns([1, 1.6, 1])

        with middle:

            selected_option = st.radio(
                "Choose an option",
                ["Login", "Create New Account"],
                horizontal=True
            )

            # --------------------------------------
            # DOCTOR REGISTRATION
            # --------------------------------------

            if selected_option == "Create New Account":

                _section("📝 Doctor Registration", "Create your account, then wait for admin approval")

                with st.form("doctor_registration"):

                    email = st.text_input("Email Address")

                    password = st.text_input(
                        "Create Password",
                        type="password"
                    )

                    confirm_password = st.text_input(
                        "Re-enter Password",
                        type="password"
                    )

                    if password:

                        st.write("### Password Strength")

                        checks = check_password_strength(password)

                        for requirement, passed in checks.items():

                            if passed:
                                st.success("✓ " + requirement)

                            else:
                                st.error("✗ " + requirement)

                    register_button = st.form_submit_button(
                        "Create Account",
                        use_container_width=True
                    )

                if register_button:

                    if not email.strip():
                        st.error("Enter your email address.")

                    elif not password:
                        st.error("Enter a password.")

                    elif not all(
                        check_password_strength(password).values()
                    ):
                        st.error(
                            "Password does not meet all requirements."
                        )

                    elif password != confirm_password:
                        st.error("Passwords do not match.")

                    else:

                        try:

                            response = client.auth.sign_up({
                                "email": email.strip(),
                                "password": password
                            })

                            if response.user:

                                st.success("Registration successful!")

                                st.info(
                                    "Administrator approval is required "
                                    "before accessing the Doctor Dashboard."
                                )

                            else:
                                st.error(
                                    "Registration could not be completed."
                                )

                        except Exception as e:
                            st.error(f"Registration failed: {e}")

            # --------------------------------------
            # DOCTOR LOGIN
            # --------------------------------------

            else:

                _section("🔐 Doctor Login", "Sign in with your registered email")

                with st.form("doctor_login"):

                    email = st.text_input("Email Address")

                    password = st.text_input(
                        "Password",
                        type="password"
                    )

                    login_button = st.form_submit_button(
                        "Login",
                        use_container_width=True
                    )

                if login_button:

                    if not email.strip() or not password:

                        st.error("Enter email and password.")

                    else:

                        try:

                            response = client.auth.sign_in_with_password({
                                "email": email.strip(),
                                "password": password
                            })

                            user = response.user
                            session = response.session

                            if user and session:

                                st.session_state["doctor_user"] = {
                                    "id": user.id,
                                    "email": user.email
                                }

                                st.session_state[
                                    "doctor_access_token"
                                ] = session.access_token

                                st.session_state[
                                    "doctor_refresh_token"
                                ] = session.refresh_token

                                st.rerun()

                            else:
                                st.error("Login failed.")

                        except Exception:

                            st.error(
                                "Login failed. Check your email, password "
                                "and email verification."
                            )

        return

    # ==========================================
    # RESTORE SESSION
    # ==========================================

    try:

        client.auth.set_session(
            st.session_state["doctor_access_token"],
            st.session_state["doctor_refresh_token"]
        )

        user_id = st.session_state["doctor_user"]["id"]

    except Exception:

        st.warning("Session expired. Please login again.")

        logout()
        return

    # ==========================================
    # DOCTOR PROFILE + APPROVAL CHECK
    # ==========================================

    try:

        profile_response = (
            client.table("doctors")
            .select("*")
            .eq("id", user_id)
            .limit(1)
            .execute()
        )

        if not profile_response.data:

            st.warning("Doctor profile not found.")

            st.info(
                "Your account is registered, but your doctor profile "
                "has not been added by the administrator yet."
            )

            if st.button("Logout", key="profile_missing_logout"):
                logout()

            return

        doctor = profile_response.data[0]

        approval_status = (
            doctor.get("approval_status") or "pending"
        ).strip().lower()

        # --------------------------------------
        # PENDING DOCTOR
        # --------------------------------------

        if approval_status == "pending":

            st.warning(
                "⏳ Your registration is waiting for admin approval."
            )

            st.info(
                "You cannot access the Doctor Dashboard until "
                "the administrator approves your account."
            )

            if st.button("Logout", key="pending_logout"):
                logout()

            return

        # --------------------------------------
        # REJECTED / DEACTIVATED DOCTOR
        # --------------------------------------

        if approval_status != "approved":

            st.error("❌ Your doctor account is not approved.")

            st.info(
                "Please contact the administrator for further details."
            )

            if st.button("Logout", key="rejected_logout"):
                logout()

            return

    except Exception as e:

        st.error(f"Unable to load doctor profile: {e}")

        if st.button("Logout", key="profile_error_logout"):
            logout()

        return

    st.session_state["doctor_approved"] = True

    # ==========================================
    # FETCH ASSIGNED ASSESSMENTS (needed for hero pills)
    # ==========================================

    try:

        patients_response = (
            client.table("patient_assignments")
            .select("*")
            .eq("assigned_doctor", user_id)
            .order("created_at", desc=True)
            .execute()
        )

        patients = patients_response.data or []

    except Exception as e:

        st.error(
            f"Unable to load assigned patients: {e}"
        )
        return

    def review_status_of(p):
        return (p.get("review_status") or "pending").lower()

    pending_count = sum(review_status_of(p) == "pending" for p in patients)
    under_review_count = sum(review_status_of(p) == "under_review" for p in patients)
    reviewed_count = sum(review_status_of(p) == "reviewed" for p in patients)
    critical_open = sum(
        1 for p in patients
        if _level(p) in ("1", "2") and review_status_of(p) != "reviewed"
    )

    current_availability = (
        doctor.get("availability") or "unavailable"
    ).lower()

    # ==========================================
    # APPROVED DOCTOR WELCOME (HERO)
    # ==========================================

    availability_pill = (
        "🟢 Available" if current_availability == "available" else "⚪ Unavailable"
    )

    st.markdown(
        f'<div class="hero"><h1>👨‍⚕️ Welcome, {_doctor_label(doctor.get("full_name"))}</h1>'
        f'<p>{st.session_state["doctor_user"]["email"]}</p>'
        f'<span class="pill">{availability_pill}</span>'
        f'<span class="pill">🚨 {critical_open} critical open</span>'
        f'<span class="pill">⏳ {pending_count} pending reviews</span></div>',
        unsafe_allow_html=True,
    )

    if st.button("🚪 Logout", key="doctor_logout"):
        logout()

    _critical_alerts_panel(client, user_id)

    st.divider()

    # ==========================================
    # DOCTOR AVAILABILITY
    # ==========================================

    _section("🟢 Doctor Availability", "New patients are auto-assigned only when you are available")

    availability_options = [
        "available",
        "unavailable"
    ]

    availability_flash = st.session_state.pop("availability_flash", None)
    if availability_flash:
        st.success(availability_flash)

    av_col1, av_col2 = st.columns([2, 1])

    with av_col1:
        selected_availability = st.selectbox(
            "Update your availability",
            availability_options,
            index=(
                availability_options.index(current_availability)
                if current_availability in availability_options
                else 1
            ),
            key="doctor_availability_select"
        )

    with av_col2:
        st.write("")
        st.write("")
        update_clicked = st.button("Update Availability", use_container_width=True)

    if update_clicked:

        try:

            update_result = client.table("doctors").update({
                "availability": selected_availability
            }).eq(
                "id", user_id
            ).eq(
                "approval_status", "approved"
            ).execute()

            if update_result.data:

                st.session_state["availability_flash"] = (
                    f"Availability updated to '{selected_availability}'."
                )
                st.rerun()

            else:

                st.error(
                    "Availability was NOT changed. The database did not update any row "
                    "(check the Row Level Security update policy on the doctors table)."
                )

        except Exception as e:

            st.error(
                f"Availability update failed: {e}"
            )

    st.divider()

    # ==========================================
    # DOCTOR DASHBOARD
    # ==========================================

    try:

        # ==========================================
        # GROUP ASSESSMENTS BY PATIENT ID
        # ==========================================

        patient_groups = {}

        for patient in patients:

            patient_code = str(
                patient.get("patient_code") or "Unknown"
            )

            if patient_code not in patient_groups:
                patient_groups[patient_code] = []

            patient_groups[patient_code].append(patient)

        unique_patient_count = len(patient_groups)

        # ==========================================
        # DASHBOARD STATISTICS
        # ==========================================

        _section("📊 Patient Statistics", "Your assigned caseload at a glance")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            _kpi("Total Patients", unique_patient_count, "🧑", "#3B82F6",
                 f"{len(patients)} assessment records")
        with col2:
            _kpi("Pending Reviews", pending_count, "⏳", "#F59E0B", "Waiting for you")
        with col3:
            _kpi("Under Review", under_review_count, "🔍", "#38BDF8", "In progress")
        with col4:
            _kpi("Reviewed", reviewed_count, "✅", "#22C55E", "Completed")

        st.write("")

        # ==========================================
        # CHARTS
        # ==========================================

        if patients:

            chart_left, chart_right = st.columns([1, 1.4])

            with chart_left:
                _section("🩺 Review Workflow", "Status of your assessments")
                _show(_donut(
                    list(STATUS_COLORS),
                    [pending_count, under_review_count, reviewed_count],
                    list(STATUS_COLORS.values()),
                    f"{len(patients)}<br><span style='font-size:12px'>total</span>",
                ))

            with chart_right:
                _section("🚦 Severity of Your Patients", "AI-predicted triage level")
                triage_counts = {}
                for p in patients:
                    lvl = _level(p)
                    if lvl:
                        triage_counts[lvl] = triage_counts.get(lvl, 0) + 1
                if triage_counts:
                    _show(_triage_bar(triage_counts))
                else:
                    st.info("No prediction data available yet.")

        st.divider()

        # ==========================================
        # PRIORITY QUEUE + RECENT PATIENTS
        # ==========================================

        queue_col, recent_col = st.columns(2)

        with queue_col:

            _section("🚨 Priority Queue", "Most severe open cases first")

            open_cases = [p for p in patients if review_status_of(p) != "reviewed"]
            open_cases.sort(key=lambda p: (int(_level(p)) if (_level(p) or "").isdigit() else 9))

            if open_cases:
                st.dataframe(
                    pd.DataFrame([{
                        "Patient ID": p.get("patient_code"),
                        "Triage": TRIAGE_LABELS.get(_level(p), "—"),
                        "Status": STATUS_ICONS.get(review_status_of(p), review_status_of(p)),
                    } for p in open_cases[:8]]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("No open cases. Great work! 🎉")

        with recent_col:

            _section("🕒 Recent Patients", "Latest 5 patients")

            if patient_groups:
                rows = []
                for patient_code, records in list(patient_groups.items())[:5]:
                    latest = records[0]
                    rows.append({
                        "Patient ID": patient_code,
                        "Latest Status": STATUS_ICONS.get(review_status_of(latest), "🟡 Pending"),
                        "Records": len(records),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No recent patients available.")

        st.divider()

        # ==========================================
        # PATIENT SEARCH
        # ==========================================

        _section("🔎 Search Patients", "Search by Patient ID or any assessment detail")

        search_query = st.text_input(
            "Search using Patient ID or patient details",
            placeholder="Enter Patient ID..."
        )

        filtered_groups = {}

        search_text = search_query.strip().lower()

        for patient_code, records in patient_groups.items():

            if not search_text:

                filtered_groups[patient_code] = records
                continue

            matches = False

            if search_text in patient_code.lower():

                matches = True

            else:

                for record in records:

                    patient_data = (
                        record.get("patient_data") or {}
                    )

                    if search_text in str(patient_data).lower():

                        matches = True
                        break

            if matches:
                filtered_groups[patient_code] = records

        st.divider()

        # ==========================================
        # PATIENT HISTORY
        # ==========================================

        _section("📚 Patient History", "Every assessment recorded for a patient")

        if patient_groups:

            patient_codes = list(patient_groups.keys())

            selected_patient_code = st.selectbox(
                "Select Patient to View History",
                patient_codes,
                key="history_patient_select"
            )

            history_records = patient_groups[
                selected_patient_code
            ]

            st.write(
                f"**Patient ID:** {selected_patient_code}  |  "
                f"**Total Records:** {len(history_records)}"
            )

            for index, record in enumerate(
                history_records,
                start=1
            ):

                created_at = record.get(
                    "created_at",
                    "Date unavailable"
                )

                review_status = record.get(
                    "review_status",
                    "pending"
                )

                with st.expander(
                    f"Assessment {index} — {created_at}"
                ):

                    st.write(
                        "**Review Status:**",
                        STATUS_ICONS.get(str(review_status).lower(), review_status)
                    )

                    patient_data = record.get("patient_data")

                    st.write("### Assessment Details")

                    if isinstance(patient_data, dict):

                        _assessment_summary(record)
                        st.json(patient_data, expanded=False)

                    elif patient_data:

                        st.write(patient_data)

                    else:

                        st.info(
                            "No assessment details available."
                        )

                    st.write("### Doctor Notes")

                    st.write(
                        record.get("doctor_notes")
                        or "No doctor notes available."
                    )

        else:

            st.info(
                "Patient history will appear after patients are assigned."
            )

        st.divider()

        # ==========================================
        # ASSIGNED PATIENTS
        # ==========================================

        _section("🧑‍⚕️ Assigned Patients", "Review, update status and add notes")

        if not patient_groups:

            st.info(
                "No patients have been assigned to you yet."
            )

        elif not filtered_groups:

            st.warning("No matching patients found.")

        else:

            st.write(
                f"Showing {len(filtered_groups)} unique patient(s)"
            )

            for patient_code, records in filtered_groups.items():

                with st.expander(
                    f"Patient: {patient_code} "
                    f"({len(records)} assessment record(s))"
                ):

                    for index, patient in enumerate(
                        records,
                        start=1
                    ):

                        st.markdown(
                            f"### Assessment {index}"
                        )

                        st.write(
                            "**Date:**",
                            patient.get(
                                "created_at",
                                "Date unavailable"
                            )
                        )

                        st.write(
                            "**Review Status:**",
                            STATUS_ICONS.get(review_status_of(patient), "🟡 Pending")
                        )

                        patient_data = patient.get("patient_data")

                        if isinstance(patient_data, dict):

                            st.write("### Patient Information")
                            _assessment_summary(patient)
                            st.json(patient_data, expanded=False)

                        elif patient_data:

                            st.write(patient_data)

                        else:

                            st.info(
                                "No assessment details available."
                            )

                        st.write("### Doctor Review")

                        status_options = [
                            "pending",
                            "under_review",
                            "reviewed"
                        ]

                        current_status = (
                            patient.get("review_status") or "pending"
                        ).lower()

                        if current_status not in status_options:
                            current_status = "pending"

                        new_status = st.selectbox(
                            "Review Status",
                            status_options,
                            index=status_options.index(current_status),
                            key=f"status_{patient['id']}"
                        )

                        doctor_notes = st.text_area(
                            "Doctor Notes",
                            value=patient.get("doctor_notes") or "",
                            key=f"notes_{patient['id']}"
                        )

                        # ---------- AI feedback (final triage level) ----------
                        st.markdown("**🤝 AI Feedback**")

                        ai_level = _level(patient)

                        existing_final = patient.get("final_triage")
                        try:
                            existing_final = (
                                int(float(existing_final))
                                if existing_final is not None else None
                            )
                        except (ValueError, TypeError):
                            existing_final = None

                        level_choices = [1, 2, 3, 4, 5]

                        def level_name(n):
                            return "Not set" if n is None else TRIAGE_LABELS[str(n)]

                        if ai_level and ai_level.isdigit() and ai_level in TRIAGE_LABELS:

                            st.caption(f"AI predicted: {TRIAGE_LABELS[ai_level]}")

                            feedback_options = [
                                "Not reviewed yet",
                                "✅ I agree with the AI",
                                "✏️ I disagree - set final level",
                            ]

                            if existing_final is None:
                                default_index = 0
                            elif str(existing_final) == ai_level:
                                default_index = 1
                            else:
                                default_index = 2

                            feedback_choice = st.radio(
                                "Do you agree with the AI prediction?",
                                feedback_options,
                                index=default_index,
                                horizontal=True,
                                key=f"feedback_{patient['id']}"
                            )

                            if feedback_choice == feedback_options[1]:
                                final_triage = int(ai_level)

                            elif feedback_choice == feedback_options[2]:
                                final_triage = st.selectbox(
                                    "Your final triage level",
                                    level_choices,
                                    index=(
                                        level_choices.index(existing_final)
                                        if existing_final in level_choices else 0
                                    ),
                                    format_func=level_name,
                                    key=f"final_{patient['id']}"
                                )

                            else:
                                final_triage = None

                        else:

                            final_choices = [None] + level_choices

                            final_triage = st.selectbox(
                                "Final triage level (no AI prediction available)",
                                final_choices,
                                index=(
                                    final_choices.index(existing_final)
                                    if existing_final in final_choices else 0
                                ),
                                format_func=level_name,
                                key=f"final_{patient['id']}"
                            )

                        if st.button(
                            "Save Review",
                            key=f"save_{patient['id']}"
                        ):

                            try:

                                client.table(
                                    "patient_assignments"
                                ).update({
                                    "review_status": new_status,
                                    "doctor_notes": doctor_notes,
                                    "final_triage": final_triage
                                }).eq(
                                    "id",
                                    patient["id"]
                                ).eq(
                                    "assigned_doctor",
                                    user_id
                                ).execute()

                                st.success(
                                    "Doctor review saved successfully!"
                                )

                                st.rerun()

                            except Exception as e:

                                if "final_triage" in str(e):
                                    st.error(
                                        "The column 'final_triage' is missing in Supabase. "
                                        "Run this in the Supabase SQL editor: "
                                        "alter table patient_assignments "
                                        "add column final_triage integer;"
                                    )
                                else:
                                    st.error(
                                        f"Unable to save review: {e}"
                                    )

                        st.divider()

    except Exception as e:

        st.error(
            f"Unable to load assigned patients: {e}"
        )