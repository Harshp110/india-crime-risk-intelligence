import streamlit as st
import pandas as pd
import json
import joblib
import plotly.express as px
import matplotlib.pyplot as plt

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="India Crime Risk Intelligence",
    page_icon="🇮🇳",
    layout="wide"
)

# ================= CSS =================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: #e5e7eb;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #020617);
    border-right: 1px solid #1e293b;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}

h1, h2, h3 {
    color: #f8fafc;
    font-weight: 700;
}

.card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(16px);
    border-radius: 18px;
    padding: 1.6rem;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 25px 50px rgba(0,0,0,0.45);
    margin-bottom: 1.2rem;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.05);
    border-radius: 14px;
    padding: 1rem;
}

.stButton>button {
    background: linear-gradient(135deg, #ef4444, #dc2626);
    color: white;
    border-radius: 14px;
    font-weight: 600;
    padding: 0.6rem 1.3rem;
    border: none;
}

.badge-low { background:#22c55e; color:black; padding:6px 14px; border-radius:999px; font-weight:700; }
.badge-medium { background:#facc15; color:black; padding:6px 14px; border-radius:999px; font-weight:700; }
.badge-high { background:#ef4444; color:white; padding:6px 14px; border-radius:999px; font-weight:700; }

.footer {
    text-align:center;
    padding:1.5rem;
    color:#94a3b8;
    font-size:14px;
}
</style>
""", unsafe_allow_html=True)

# ================= SESSION =================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.role = None

# ================= LOADERS =================
@st.cache_data
def load_data():
    df = pd.read_csv("data/state_crime_2001_2012.csv")

    df["STATE/UT"] = df["STATE/UT"].str.upper()
    df["STATE/UT"] = df["STATE/UT"].replace({
        "ANDAMAN & NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
        "DELHI UT": "DELHI"
    })

    crime_cols = df.select_dtypes(include="number").columns.tolist()
    crime_cols.remove("YEAR")
    df["Total_Crime"] = df[crime_cols].sum(axis=1)

    return df, crime_cols

@st.cache_resource
def load_model():
    return (
        joblib.load("crime_risk_model.pkl"),
        joblib.load("risk_label_encoder.pkl")
    )

@st.cache_data
def load_geojson():
    with open("india_states.geojson", "r", encoding="utf-8") as f:
        return json.load(f)

# ================= LOGIN =================
def login_page():
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 🇮🇳 India Crime Risk Intelligence")
    st.caption("AI-powered NCRB crime analytics platform")

    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")
    role = st.selectbox("Login as", ["Student", "Reporter", "Researcher"])

    if st.button("Login"):
        if user and pwd:
            st.session_state.logged_in = True
            st.session_state.role = role
            st.rerun()
        else:
            st.error("Invalid credentials")

    st.markdown("</div>", unsafe_allow_html=True)

# ================= DASHBOARD =================
def dashboard():
    df, crime_cols = load_data()
    model, le = load_model()
    india_geo = load_geojson()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "State Analysis", "India Heatmap", "Animated Heatmap", "Risk Level Map", "Logout"]
    )

    if page == "Logout":
        st.session_state.logged_in = False
        st.session_state.role = None
        st.rerun()

    # ---------- HOME ----------
    if page == "Home":
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("## 🇮🇳 India Crime Risk Intelligence Platform")
        st.markdown("""
        AI-driven system analyzing NCRB data to identify
        <b>crime intensity, trends, and regional risk levels</b>
        across Indian states.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("📊 Records", f"{len(df):,}")
        c2.metric("🗺️ States / UTs", df["STATE/UT"].nunique())
        c3.metric("⏳ Years", f"{df.YEAR.min()} – {df.YEAR.max()}")

    # ---------- STATE ANALYSIS ----------
    if page == "State Analysis":
        st.markdown("## 📍 State-wise Crime Analysis")

        state = st.selectbox("Select State / UT", sorted(df["STATE/UT"].unique()))
        year = st.slider("Year", int(df.YEAR.min()), int(df.YEAR.max()), int(df.YEAR.max()))

        row = df[(df["STATE/UT"] == state) & (df["YEAR"] == year)]
        total = int(row["Total_Crime"].values[0])
        risk = le.inverse_transform([model.predict(row[crime_cols])[0]])[0]

        badge = (
            "<span class='badge-low'>LOW</span>" if risk == "Low" else
            "<span class='badge-medium'>MEDIUM</span>" if risk == "Medium" else
            "<span class='badge-high'>HIGH</span>"
        )

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.metric("Total Crimes", f"{total:,}")
        st.markdown(f"### Risk Level: {badge}", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        trend = df[df["STATE/UT"] == state].sort_values("YEAR")
        plt.figure()
        plt.plot(trend["YEAR"], trend["Total_Crime"], linewidth=3)
        plt.xlabel("Year")
        plt.ylabel("Total Crimes")
        plt.grid(alpha=0.3)
        st.pyplot(plt)

    # ---------- INDIA HEATMAP ----------
    if page == "India Heatmap":
        year = st.slider("Year", int(df.YEAR.min()), int(df.YEAR.max()), int(df.YEAR.max()))
        year_df = df[df.YEAR == year]

        fig = px.choropleth(
            year_df,
            geojson=india_geo,
            locations="STATE/UT",
            featureidkey="properties.ST_NM",
            color="Total_Crime",
            color_continuous_scale="Reds",
            title=f"India Crime Heatmap ({year})"
        )

        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    # ---------- ANIMATED ----------
    if page == "Animated Heatmap":
        fig = px.choropleth(
            df,
            geojson=india_geo,
            locations="STATE/UT",
            featureidkey="properties.ST_NM",
            color="Total_Crime",
            animation_frame="YEAR",
            color_continuous_scale="Reds",
            title="India Crime Intensity Over Time"
        )

        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    # ---------- RISK MAP ----------
    if page == "Risk Level Map":
        year = st.slider("Year", int(df.YEAR.min()), int(df.YEAR.max()), int(df.YEAR.max()), key="risk")
        year_df = df[df.YEAR == year].copy()
        year_df["Risk"] = le.inverse_transform(model.predict(year_df[crime_cols]))

        fig = px.choropleth(
            year_df,
            geojson=india_geo,
            locations="STATE/UT",
            featureidkey="properties.ST_NM",
            color="Risk",
            color_discrete_map={
                "Low": "#22c55e",
                "Medium": "#facc15",
                "High": "#ef4444"
            },
            title=f"Crime Risk Levels ({year})"
        )

        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

# ================= MAIN =================
if not st.session_state.logged_in:
    login_page()
else:
    dashboard()

# ================= FOOTER =================
st.markdown(
    "<div class='footer'>Built by <b>Harsh S. Pandav</b> | AI-Based Crime Risk Intelligence System</div>",
    unsafe_allow_html=True
)
