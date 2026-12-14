
import streamlit as st
from supabase_client import get_admin_client


def create_emergency_alert(patient_code, assigned_doctor, triage_acuity):
    """Save a high-priority patient alert in Supabase."""

    supabase = get_admin_client()

    if triage_acuity not in [1, 2]:
        return False, "Emergency alert is only for Level 1 and Level 2."

    message = (
        "Critical emergency case"
        if triage_acuity == 1
        else "High-priority emergency case"
    )

    alert_data = {
        "patient_code": patient_code,
        "assigned_doctor": assigned_doctor,
        "triage_acuity": int(triage_acuity),
        "alert_message": message,
        "alert_status": "pending"
    }

    try:
        supabase.table("emergency_alerts").insert(alert_data).execute()
        return True, "Emergency alert created successfully."

    except Exception as e:
        return False, f"Alert creation failed: {e}"


def get_emergency_alerts():
    """Fetch emergency alerts."""

    supabase = get_admin_client()

    try:
        response = (
            supabase.table("emergency_alerts")
            .select("*")
            .order("created_at", desc=True)
            .execute()
        )
        return response.data or []

    except Exception as e:
        st.error(f"Unable to load alerts: {e}")
        return []
