
import streamlit as st
from supabase import create_client


def get_auth_client():
    """Create a separate authenticated client for each Streamlit session."""
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )


@st.cache_resource
def get_admin_client():
    """Server-side database client for trusted administrative operations."""
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_SECRET_KEY"]
    )
