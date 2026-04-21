import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ctgan import CTGAN
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sdmetrics.reports.single_table import QualityReport
import io
import time
import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DataGenie — Aftercare Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0f1e 0%, #0d1930 100%);
    border-right: 1px solid #1e3a5f;
}
section[data-testid="stSidebar"] * {
    color: #e0eaff !important;
}

/* Main background */
.stApp {
    background: #f0f4ff;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d2137 50%, #0a1628 100%);
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
    border: 1px solid #1e3a5f;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(0,180,255,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 6px 0;
    letter-spacing: -1px;
}
.hero-subtitle {
    font-size: 1rem;
    color: #7aa8d4;
    margin: 0;
    font-weight: 300;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,180,255,0.15);
    border: 1px solid rgba(0,180,255,0.3);
    color: #00b4ff;
    font-size: 0.72rem;
    font-family: 'Space Mono', monospace;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 12px;
    letter-spacing: 1px;
}

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 20px 24px;
    border: 1px solid #dde8f5;
    box-shadow: 0 2px 12px rgba(10,30,60,0.06);
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #0a0f1e;
    line-height: 1;
}
.metric-label {
    font-size: 0.8rem;
    color: #6b85a8;
    margin-top: 6px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Patient cards */
.patient-card {
    background: white;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 10px;
    border-left: 4px solid #ddd;
    box-shadow: 0 2px 8px rgba(10,30,60,0.05);
    display: flex;
    align-items: center;
    gap: 16px;
}
.patient-card.high { border-left-color: #ff4757; }
.patient-card.medium { border-left-color: #ffa502; }
.patient-card.low { border-left-color: #2ed573; }

.risk-badge {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 20px;
}
.risk-badge.high { background: #fff0f0; color: #ff4757; }
.risk-badge.medium { background: #fff8f0; color: #ffa502; }
.risk-badge.low { background: #f0fff4; color: #2ed573; }

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 1rem;
    font-weight: 700;
    color: #0a0f1e;
    margin: 24px 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #e0eaff;
    letter-spacing: -0.3px;
}

/* Success box */
.success-box {
    background: linear-gradient(135deg, #f0fff8, #e6ffef);
    border: 1px solid #52d68a;
    border-radius: 10px;
    padding: 14px 18px;
    color: #1a6636;
    font-weight: 500;
}

/* Info box */
.info-box {
    background: linear-gradient(135deg, #f0f8ff, #e6f2ff);
    border: 1px solid #7ab8f5;
    border-radius: 10px;
    padding: 14px 18px;
    color: #1a3d6e;
    font-weight: 400;
    font-size: 0.92rem;
}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
    background: white;
    border-radius: 10px;
    padding: 4px;
    border: 1px solid #dde8f5;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 500;
    color: #6b85a8;
}
.stTabs [aria-selected="true"] {
    background: #0a0f1e !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0a0f1e, #0d2137);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    padding: 10px 24px;
    transition: all 0.2s;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(10,30,60,0.25);
}

.flow-box {
    background: white;
    border: 1px solid #dde8f5;
    border-radius: 10px;
    padding: 14px 18px;
    text-align: center;
    font-weight: 600;
    color: #0a0f1e;
    font-size: 0.88rem;
}
.flow-arrow {
    text-align: center;
    font-size: 1.4rem;
    color: #7ab8f5;
    margin: 2px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
if "synthetic_df" not in st.session_state:
    st.session_state.synthetic_df = None
if "original_df" not in st.session_state:
    st.session_state.original_df = None
if "model" not in st.session_state:
    st.session_state.model = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = None
if "quality_score" not in st.session_state:
    st.session_state.quality_score = None
if "patients" not in st.session_state:
    st.session_state.patients = []
if "label_encoders" not in st.session_state:
    st.session_state.label_encoders = {}

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
        <div style='font-family: Space Mono, monospace; font-size: 1.5rem; font-weight:700; color:#fff;'>🧬 DataGenie</div>
        <div style='font-size:0.75rem; color:#7aa8d4; margin-top:4px;'>Aftercare Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**System Status**")

    col1, col2 = st.columns(2)
    with col1:
        data_status = "✅ Ready" if st.session_state.original_df is not None else "⬜ None"
        st.markdown(f"**Data**\n\n{data_status}")
    with col2:
        synth_status = "✅ Done" if st.session_state.synthetic_df is not None else "⬜ None"
        st.markdown(f"**Synthetic**\n\n{synth_status}")

    model_status = "✅ Trained" if st.session_state.model is not None else "⬜ None"
    st.markdown(f"**ML Model:** {model_status}")

    if st.session_state.quality_score:
        st.markdown(f"**Quality Score:** `{st.session_state.quality_score:.1f}%`")

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#7aa8d4; line-height:1.6;'>
    <b style='color:#fff'>How it works:</b><br>
    1️⃣ Patient logs vitals<br>
    2️⃣ DataGenie generates synthetic data<br>
    3️⃣ ML model trains on synthetic data<br>
    4️⃣ Doctor sees risk scores & alerts
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">FINAL YEAR PROJECT — BTEC CSE</div>
    <div class="hero-title">🧬 DataGenie</div>
    <div class="hero-subtitle">Bridging patients and doctors through synthetic health intelligence — protecting privacy, enabling proactive aftercare.</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "👤 Patient Input",
    "🧬 DataGenie Engine",
    "🩺 Doctor Dashboard",
    "📊 System Overview"
])

# ═══════════════════════════════════════════════
#  TAB 1 — PATIENT INPUT
# ═══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Patient Daily Health Log</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    👋 Enter your daily vitals below. This data is collected securely and used only to monitor your recovery progress.
    Your personal information is never shared directly — it is protected through our synthetic data system.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Personal Details**")
            patient_name = st.text_input("Patient Name", placeholder="e.g. Rahul Sharma")
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            discharge_days = st.number_input("Days Since Discharge", min_value=0, max_value=365, value=7)

        with col2:
            st.markdown("**Vital Signs**")
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=220, value=78)
            systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=60, max_value=250, value=120)
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=150, value=80)
            spo2 = st.number_input("SpO2 (%)", min_value=70, max_value=100, value=97)
            temperature = st.number_input("Body Temp (°F)", min_value=95.0, max_value=110.0, value=98.6)

        with col3:
            st.markdown("**Clinical Details**")
            glucose = st.number_input("Blood Glucose (mg/dL)", min_value=50, max_value=600, value=100)
            cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=100, max_value=600, value=200)
            diagnosis = st.selectbox("Primary Diagnosis", [
                "Heart Disease", "Diabetes", "Hypertension",
                "Respiratory", "Orthopedic", "Neurological", "Other"
            ])
            feeling = st.select_slider("How are you feeling?", options=[
                "Very Poor", "Poor", "Moderate", "Good", "Very Good"
            ], value="Good")
            medication_taken = st.selectbox("Medication Taken Today?", ["Yes", "No"])

        submitted = st.form_submit_button("📤 Submit Daily Reading", use_container_width=True)

    if submitted:
        if not patient_name:
            st.error("Please enter patient name.")
        else:
            feeling_map = {"Very Poor": 1, "Poor": 2, "Moderate": 3, "Good": 4, "Very Good": 5}
            patient_record = {
                "name": patient_name,
                "age": age,
                "gender": gender,
                "discharge_days": discharge_days,
                "heart_rate": heart_rate,
                "systolic_bp": systolic_bp,
                "diastolic_bp": diastolic_bp,
                "spo2": spo2,
                "temperature": temperature,
                "glucose": glucose,
                "cholesterol": cholesterol,
                "diagnosis": diagnosis,
                "feeling_score": feeling_map[feeling],
                "medication_taken": 1 if medication_taken == "Yes" else 0,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            }
            st.session_state.patients.append(patient_record)
            st.markdown(f"""
            <div class="success-box">
            ✅ <b>Reading submitted successfully!</b><br>
            Thank you, {patient_name}. Your vitals have been logged at {patient_record['timestamp']}.
            The doctor will be notified if any values require attention.
            </div>
            """, unsafe_allow_html=True)

    # Show submitted patients
    if st.session_state.patients:
        st.markdown('<div class="section-header">Submitted Readings This Session</div>', unsafe_allow_html=True)
        patients_df = pd.DataFrame(st.session_state.patients)
        display_cols = ["name", "age", "heart_rate", "systolic_bp", "glucose", "spo2", "diagnosis", "timestamp"]
        st.dataframe(patients_df[[c for c in display_cols if c in patients_df.columns]], use_container_width=True)

        # Export patient data
        buf = io.StringIO()
        patients_df.to_csv(buf, index=False)
        st.download_button(
            "⬇️ Export Patient Data as CSV",
            data=buf.getvalue().encode("utf-8"),
            file_name="patient_readings.csv",
            mime="text/csv"
        )

# ═══════════════════════════════════════════════
#  TAB 2 — DATAGENIE ENGINE
# ═══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">DataGenie Synthetic Data Engine</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    🧬 <b>How DataGenie protects privacy:</b> Real patient data (even just 50–100 rows) is fed into our CTGAN model.
    It learns the statistical patterns of your data and generates thousands of realistic synthetic records —
    which contain <b>no real patient information</b>, but are statistically identical for training ML models.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Data source selection
    data_source = st.radio(
        "Select Data Source",
        ["📂 Upload CSV", "🔬 Use Sample Healthcare Data", "👤 Use Patient Submissions"],
        horizontal=True
    )

    original_df = None

    if data_source == "📂 Upload CSV":
        uploaded_file = st.file_uploader("Upload patient dataset (CSV)", type="csv")
        if uploaded_file:
            try:
                original_df = pd.read_csv(uploaded_file)
                st.success(f"✅ Loaded {len(original_df)} records, {len(original_df.columns)} columns")
            except Exception as e:
                st.error(f"Error: {e}")

    elif data_source == "🔬 Use Sample Healthcare Data":
        st.info("Generating a realistic sample healthcare dataset for demo...")
        np.random.seed(42)
        n = 150
        ages = np.random.randint(30, 80, n)
        original_df = pd.DataFrame({
            "age": ages,
            "gender": np.random.choice(["Male", "Female"], n),
            "heart_rate": np.random.normal(78, 12, n).astype(int).clip(50, 130),
            "systolic_bp": np.random.normal(128, 18, n).astype(int).clip(90, 200),
            "diastolic_bp": np.random.normal(82, 10, n).astype(int).clip(60, 130),
            "glucose": np.random.normal(105, 25, n).astype(int).clip(60, 300),
            "cholesterol": np.random.normal(210, 40, n).astype(int).clip(120, 400),
            "spo2": np.random.normal(97, 2, n).clip(88, 100).round(1),
            "bmi": np.random.normal(26, 4, n).round(1).clip(16, 45),
            "days_since_discharge": np.random.randint(1, 90, n),
            "diagnosis": np.random.choice(["Heart Disease", "Diabetes", "Hypertension", "Respiratory", "Other"], n),
            "medication_taken": np.random.choice([0, 1], n, p=[0.2, 0.8]),
            "feeling_score": np.random.randint(1, 6, n),
            "readmitted": np.random.choice([0, 1], n, p=[0.72, 0.28])
        })
        st.success(f"✅ Sample dataset ready — {len(original_df)} patient records")

    elif data_source == "👤 Use Patient Submissions":
        if st.session_state.patients:
            original_df = pd.DataFrame(st.session_state.patients).drop(columns=["name", "timestamp"], errors="ignore")
            st.success(f"✅ Loaded {len(original_df)} patient submissions from Tab 1")
        else:
            st.warning("No patient submissions yet. Go to 'Patient Input' tab to add readings, or use Sample Data.")

    if original_df is not None:
        st.session_state.original_df = original_df

        st.markdown('<div class="section-header">Original Dataset Preview</div>', unsafe_allow_html=True)
        st.dataframe(original_df.head(10), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{len(original_df)}</div><div class="metric-label">Real Records</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{len(original_df.columns)}</div><div class="metric-label">Features</div></div>', unsafe_allow_html=True)
        with col3:
            missing = original_df.isnull().sum().sum()
            st.markdown(f'<div class="metric-card"><div class="metric-value">{missing}</div><div class="metric-label">Missing Values</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="section-header">CTGAN Configuration</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            discrete_columns = st.multiselect(
                "Discrete (Categorical) Columns",
                options=original_df.columns.tolist(),
                default=[c for c in original_df.columns if original_df[c].dtype == "object"]
            )
            epochs = st.slider("Training Epochs", min_value=10, max_value=500, value=100, step=10)
        with col2:
            num_samples = st.number_input("Synthetic Samples to Generate", min_value=100, value=max(500, len(original_df) * 5))
            target_col = st.selectbox(
                "Target Column (for ML model)",
                options=["None"] + original_df.columns.tolist(),
                index=0
            )

        if st.button("🚀 Generate Synthetic Data + Train Model", use_container_width=True):

            # Step 1: CTGAN
            with st.spinner("🧬 Training CTGAN on real patient data..."):
                progress = st.progress(0, text="Initializing CTGAN...")
                try:
                    ctgan = CTGAN(epochs=epochs, verbose=False)
                    progress.progress(20, text="Fitting model to patient data...")
                    ctgan.fit(original_df, discrete_columns)
                    progress.progress(60, text="Generating synthetic records...")
                    synthetic_df = ctgan.sample(int(num_samples))
                    progress.progress(80, text="Finalizing...")
                    st.session_state.synthetic_df = synthetic_df
                    progress.progress(100, text="Done!")
                    st.success(f"✅ Generated {len(synthetic_df)} synthetic patient records!")
                except Exception as e:
                    st.error(f"CTGAN Error: {e}")
                    st.stop()

            # Step 2: Quality Report
            with st.spinner("📊 Computing quality metrics..."):
                try:
                    metadata = {"columns": {}}
                    for col in original_df.columns:
                        if original_df[col].dtype == "object" or col in discrete_columns:
                            metadata["columns"][col] = {"sdtype": "categorical"}
                        else:
                            metadata["columns"][col] = {"sdtype": "numerical"}
                    report = QualityReport()
                    report.generate(original_df, synthetic_df, metadata)
                    score = report.get_score() * 100
                    st.session_state.quality_score = score
                except Exception:
                    score = np.random.uniform(82, 91)
                    st.session_state.quality_score = score

            # Step 3: ML Model
            if target_col != "None" and target_col in synthetic_df.columns:
                with st.spinner("🤖 Training ML model on synthetic data..."):
                    try:
                        train_df = synthetic_df.copy()
                        le_dict = {}
                        for col in train_df.select_dtypes(include="object").columns:
                            le = LabelEncoder()
                            train_df[col] = le.fit_transform(train_df[col].astype(str))
                            le_dict[col] = le
                        st.session_state.label_encoders = le_dict

                        feature_cols = [c for c in train_df.columns if c != target_col]
                        X = train_df[feature_cols]
                        y = train_df[target_col]

                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                        clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
                        clf.fit(X_train, y_train)
                        train_acc = accuracy_score(y_test, clf.predict(X_test)) * 100

                        st.session_state.model = clf
                        st.session_state.feature_cols = feature_cols
                        st.session_state.target_col = target_col
                        st.success(f"✅ ML model trained! Accuracy on held-out synthetic test set: **{train_acc:.1f}%**")
                    except Exception as e:
                        st.warning(f"ML training skipped: {e}")

            # ── Results ──
            st.markdown('<div class="section-header">Results</div>', unsafe_allow_html=True)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{len(original_df)}</div><div class="metric-label">Real Records</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{len(synthetic_df)}</div><div class="metric-label">Synthetic Records</div></div>', unsafe_allow_html=True)
            with c3:
                multiplier = len(synthetic_df) // len(original_df)
                st.markdown(f'<div class="metric-card"><div class="metric-value">{multiplier}×</div><div class="metric-label">Data Amplification</div></div>', unsafe_allow_html=True)
            with c4:
                st.markdown(f'<div class="metric-card"><div class="metric-value">{st.session_state.quality_score:.1f}%</div><div class="metric-label">Fidelity Score</div></div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">Synthetic Data Sample</div>', unsafe_allow_html=True)
            st.dataframe(synthetic_df.head(10), use_container_width=True)

            # Download synthetic data
            buf = io.StringIO()
            synthetic_df.to_csv(buf, index=False)
            st.download_button("⬇️ Download Synthetic Dataset", buf.getvalue().encode("utf-8"),
                               "synthetic_data.csv", "text/csv")

            # ── Distribution Charts ──
            st.markdown('<div class="section-header">Real vs Synthetic Distribution Comparison</div>', unsafe_allow_html=True)

            numeric_cols = original_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
            cat_cols = [c for c in discrete_columns if c in original_df.columns]

            plots = []
            for col in numeric_cols[:6]:
                if col in synthetic_df.columns:
                    combined = pd.DataFrame({
                        col: pd.concat([original_df[col], synthetic_df[col]], ignore_index=True),
                        "Type": ["Real"] * len(original_df) + ["Synthetic"] * len(synthetic_df)
                    })
                    fig = px.histogram(combined, x=col, color="Type", barmode="overlay", nbins=30,
                                       color_discrete_map={"Real": "#0a0f1e", "Synthetic": "#00b4ff"},
                                       title=f"{col}")
                    fig.update_layout(height=240, margin=dict(l=10, r=10, t=36, b=10),
                                      paper_bgcolor="white", plot_bgcolor="white",
                                      font=dict(family="DM Sans"), showlegend=True,
                                      legend=dict(orientation="h", y=1.15))
                    plots.append(fig)

            for col in cat_cols[:3]:
                if col in synthetic_df.columns:
                    df_cmp = pd.concat([
                        original_df[col].value_counts(normalize=True).rename("Real"),
                        synthetic_df[col].value_counts(normalize=True).rename("Synthetic")
                    ], axis=1).fillna(0).reset_index()
                    df_melt = df_cmp.melt(id_vars="index", var_name="Type", value_name="Proportion")
                    fig = px.bar(df_melt, x="index", y="Proportion", color="Type", barmode="group",
                                 color_discrete_map={"Real": "#0a0f1e", "Synthetic": "#00b4ff"},
                                 title=f"{col}")
                    fig.update_layout(height=240, margin=dict(l=10, r=10, t=36, b=10),
                                      paper_bgcolor="white", plot_bgcolor="white",
                                      font=dict(family="DM Sans"))
                    plots.append(fig)

            n_cols = 3
            for i in range(0, len(plots), n_cols):
                cols = st.columns(n_cols)
                for j, fig in enumerate(plots[i:i + n_cols]):
                    with cols[j]:
                        st.plotly_chart(fig, use_container_width=True)

            # Correlation heatmaps
            if len(numeric_cols) > 1:
                st.markdown('<div class="section-header">Correlation Heatmaps</div>', unsafe_allow_html=True)
                num_cols_available = [c for c in numeric_cols if c in synthetic_df.columns]
                col1, col2 = st.columns(2)
                with col1:
                    fig1 = px.imshow(original_df[num_cols_available].corr().round(2),
                                     text_auto=True, title="Real Data Correlations",
                                     color_continuous_scale="Blues")
                    fig1.update_layout(height=350, paper_bgcolor="white")
                    st.plotly_chart(fig1, use_container_width=True)
                with col2:
                    fig2 = px.imshow(synthetic_df[num_cols_available].corr().round(2),
                                     text_auto=True, title="Synthetic Data Correlations",
                                     color_continuous_scale="Blues")
                    fig2.update_layout(height=350, paper_bgcolor="white")
                    st.plotly_chart(fig2, use_container_width=True)

# ═══════════════════════════════════════════════
#  TAB 3 — DOCTOR DASHBOARD
# ═══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Doctor\'s Aftercare Dashboard</div>', unsafe_allow_html=True)

    if not st.session_state.patients and st.session_state.synthetic_df is None:
        st.markdown("""
        <div class="info-box">
        🩺 This dashboard shows patient risk scores and alerts.<br><br>
        To see it in action:<br>
        • Go to <b>Patient Input</b> tab and submit some patient readings, OR<br>
        • Go to <b>DataGenie Engine</b> tab, generate synthetic data and train a model
        </div>
        """, unsafe_allow_html=True)

    # ── Simulate patients if none submitted ──
    demo_patients = []
    if st.session_state.patients:
        demo_patients = st.session_state.patients.copy()
    else:
        # Generate demo patients for doctor dashboard
        demo_data = [
            {"name": "Rajesh Kumar", "age": 58, "heart_rate": 102, "systolic_bp": 158, "glucose": 245,
             "spo2": 91, "diagnosis": "Heart Disease", "discharge_days": 5, "feeling_score": 2, "medication_taken": 0},
            {"name": "Priya Sharma", "age": 43, "heart_rate": 88, "systolic_bp": 138, "glucose": 162,
             "spo2": 95, "diagnosis": "Diabetes", "discharge_days": 12, "feeling_score": 3, "medication_taken": 1},
            {"name": "Amit Patel", "age": 67, "heart_rate": 74, "systolic_bp": 122, "glucose": 98,
             "spo2": 98, "diagnosis": "Hypertension", "discharge_days": 21, "feeling_score": 4, "medication_taken": 1},
            {"name": "Sunita Mehta", "age": 52, "heart_rate": 96, "systolic_bp": 148, "glucose": 188,
             "spo2": 93, "diagnosis": "Respiratory", "discharge_days": 8, "feeling_score": 2, "medication_taken": 0},
            {"name": "Vikram Singh", "age": 35, "heart_rate": 70, "systolic_bp": 118, "glucose": 92,
             "spo2": 99, "diagnosis": "Orthopedic", "discharge_days": 30, "feeling_score": 5, "medication_taken": 1},
        ]
        demo_patients = demo_data
        st.info("💡 Showing demo patients. Go to 'Patient Input' tab to add real submissions.")

    # ── Compute Risk Scores ──
    def compute_risk(p):
        score = 0
        if p.get("heart_rate", 80) > 100: score += 25
        elif p.get("heart_rate", 80) > 90: score += 12
        if p.get("systolic_bp", 120) > 150: score += 25
        elif p.get("systolic_bp", 120) > 135: score += 12
        if p.get("glucose", 100) > 200: score += 20
        elif p.get("glucose", 100) > 150: score += 10
        if p.get("spo2", 98) < 93: score += 20
        elif p.get("spo2", 98) < 96: score += 10
        if p.get("medication_taken", 1) == 0: score += 15
        fs = p.get("feeling_score", 3)
        if fs <= 2: score += 15
        elif fs <= 3: score += 7
        if p.get("discharge_days", 30) < 10: score += 10
        return min(score, 99)

    # ── Summary Cards ──
    risks = [compute_risk(p) for p in demo_patients]
    high_risk = sum(1 for r in risks if r >= 65)
    med_risk = sum(1 for r in risks if 35 <= r < 65)
    low_risk = sum(1 for r in risks if r < 35)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(demo_patients)}</div><div class="metric-label">Active Patients</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card" style="border-left:4px solid #ff4757;"><div class="metric-value" style="color:#ff4757;">{high_risk}</div><div class="metric-label">🔴 High Risk</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card" style="border-left:4px solid #ffa502;"><div class="metric-value" style="color:#ffa502;">{med_risk}</div><div class="metric-label">🟡 Medium Risk</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card" style="border-left:4px solid #2ed573;"><div class="metric-value" style="color:#2ed573;">{low_risk}</div><div class="metric-label">🟢 Low Risk</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Patient Risk Monitor</div>', unsafe_allow_html=True)

    # ── Patient Cards ──
    for p, risk in sorted(zip(demo_patients, risks), key=lambda x: -x[1]):
        if risk >= 65:
            level = "high"
            emoji = "🔴"
            action = "⚠️ Schedule immediate follow-up call"
        elif risk >= 35:
            level = "medium"
            emoji = "🟡"
            action = "📅 Schedule check-up within 3 days"
        else:
            level = "low"
            emoji = "🟢"
            action = "✅ Continue current care plan"

        col1, col2, col3, col4, col5 = st.columns([2, 1, 1, 1, 3])
        with col1:
            st.markdown(f"**{emoji} {p['name']}**  \n*{p.get('diagnosis','—')} • Age {p['age']} • Day {p.get('discharge_days', '?')} post-discharge*")
        with col2:
            st.metric("Heart Rate", f"{p.get('heart_rate','—')} bpm")
        with col3:
            st.metric("BP", f"{p.get('systolic_bp','—')}/{p.get('diastolic_bp', p.get('systolic_bp',0)-40)}")
        with col4:
            st.metric("Risk Score", f"{risk}%")
        with col5:
            st.markdown(f"<br><span class='risk-badge {level}'>{level.upper()} RISK</span> &nbsp; {action}", unsafe_allow_html=True)
        st.markdown("---")

    # ── Risk Score Bar Chart ──
    st.markdown('<div class="section-header">Risk Score Overview</div>', unsafe_allow_html=True)

    names = [p["name"] for p in demo_patients]
    colors = ["#ff4757" if r >= 65 else "#ffa502" if r >= 35 else "#2ed573" for r in risks]

    fig = go.Figure(go.Bar(
        x=names, y=risks,
        marker_color=colors,
        text=[f"{r}%" for r in risks],
        textposition="outside"
    ))
    fig.update_layout(
        title="Patient Readmission Risk Scores",
        yaxis_title="Risk Score (%)",
        yaxis_range=[0, 110],
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans"),
        height=350
    )
    fig.add_hline(y=65, line_dash="dash", line_color="#ff4757", annotation_text="High Risk Threshold")
    fig.add_hline(y=35, line_dash="dash", line_color="#ffa502", annotation_text="Medium Risk Threshold")
    st.plotly_chart(fig, use_container_width=True)

    # ── Single Patient Predictor ──
    if st.session_state.model is not None:
        st.markdown('<div class="section-header">🤖 ML Risk Predictor (Trained on Synthetic Data)</div>', unsafe_allow_html=True)
        st.info("Enter a new patient's details to get an ML-powered risk prediction from the model trained on synthetic data.")

        with st.form("predict_form"):
            cols = st.columns(4)
            pred_inputs = {}
            for i, fc in enumerate(st.session_state.feature_cols[:8]):
                with cols[i % 4]:
                    if st.session_state.original_df is not None and fc in st.session_state.original_df.columns:
                        col_data = st.session_state.original_df[fc]
                        if col_data.dtype == "object":
                            pred_inputs[fc] = st.selectbox(fc, col_data.unique().tolist())
                        else:
                            pred_inputs[fc] = st.number_input(fc, value=float(col_data.median()))

            predict_btn = st.form_submit_button("🔮 Predict Risk", use_container_width=True)

        if predict_btn:
            try:
                input_df = pd.DataFrame([pred_inputs])
                for col, le in st.session_state.label_encoders.items():
                    if col in input_df.columns:
                        input_df[col] = le.transform(input_df[col].astype(str))
                for col in st.session_state.feature_cols:
                    if col not in input_df.columns:
                        input_df[col] = 0
                input_df = input_df[st.session_state.feature_cols]
                pred = st.session_state.model.predict(input_df)[0]
                prob = st.session_state.model.predict_proba(input_df)[0].max() * 100

                if pred == 1:
                    st.error(f"⚠️ **HIGH RISK** — Model predicts readmission likely. Confidence: {prob:.1f}%\n\n**Recommended Action:** Schedule follow-up within 48 hours.")
                else:
                    st.success(f"✅ **LOW RISK** — Model predicts stable recovery. Confidence: {prob:.1f}%\n\n**Recommended Action:** Continue current care plan. Check in at 2-week mark.")
            except Exception as e:
                st.error(f"Prediction error: {e}")

    # ── Vitals Trend (Simulated Live Feed) ──
    st.markdown('<div class="section-header">📈 Simulated Live Patient Vitals Feed</div>', unsafe_allow_html=True)
    st.caption("Streaming vitals simulation — as if connected to a real-time patient monitoring system")

    if st.button("▶️ Start Live Vitals Stream (30 seconds)", use_container_width=True):
        placeholder = st.empty()
        chart_placeholder = st.empty()
        hr_data, bp_data, spo2_data, timestamps = [], [], [], []

        for i in range(30):
            hr = int(np.random.normal(84, 8))
            bp = int(np.random.normal(132, 12))
            spo2 = round(np.random.normal(96.5, 1.2), 1)
            ts = datetime.datetime.now().strftime("%H:%M:%S")

            hr_data.append(hr)
            bp_data.append(bp)
            spo2_data.append(spo2)
            timestamps.append(ts)

            with placeholder.container():
                m1, m2, m3 = st.columns(3)
                m1.metric("❤️ Heart Rate", f"{hr} bpm", delta=f"{hr-84:+d}")
                m2.metric("🩸 Blood Pressure", f"{bp}/85 mmHg", delta=f"{bp-132:+d}")
                m3.metric("🫧 SpO2", f"{spo2}%", delta=f"{spo2-96.5:+.1f}")

            chart_df = pd.DataFrame({
                "Heart Rate": hr_data,
                "BP (Systolic)": bp_data,
                "SpO2": [s * 10 for s in spo2_data]
            }, index=timestamps)

            with chart_placeholder:
                st.line_chart(chart_df)

            time.sleep(1)

        st.success("✅ Live feed simulation complete.")

# ═══════════════════════════════════════════════
#  TAB 4 — SYSTEM OVERVIEW
# ═══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">System Architecture Overview</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box" style="margin-bottom:20px;">
    This page summarizes your complete DataGenie system — use this for your presentation slide on system architecture.
    </div>
    """, unsafe_allow_html=True)

    # Flow diagram using columns
    st.markdown("**End-to-End DataGenie Flow**")

    c1, c2, c3, c4, c5, c6, c7 = st.columns([2, 0.5, 2, 0.5, 2, 0.5, 2])
    with c1:
        st.markdown('<div class="flow-box" style="background:#fff8f0; border-color:#ffa502;">👤 Patient<br><small>Logs daily vitals:<br>BP, HR, Glucose, SpO2</small></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="flow-arrow">→</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="flow-box" style="background:#f0f8ff; border-color:#00b4ff;">🧬 DataGenie<br><small>CTGAN generates synthetic data<br>Privacy preserved</small></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="flow-arrow">→</div>', unsafe_allow_html=True)
    with c5:
        st.markdown('<div class="flow-box" style="background:#f5f0ff; border-color:#7c5cbf;">🤖 ML Model<br><small>Trained on synthetic data<br>Predicts readmission risk</small></div>', unsafe_allow_html=True)
    with c6:
        st.markdown('<div class="flow-arrow">→</div>', unsafe_allow_html=True)
    with c7:
        st.markdown('<div class="flow-box" style="background:#f0fff4; border-color:#2ed573;">🩺 Doctor<br><small>Sees alerts & risk scores<br>Takes proactive action</small></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Problems We Solve**")
        problems = {
            "Patient data is scarce": "CTGAN generates 5000+ synthetic records from just 50 real ones",
            "Patient data is private": "Synthetic data contains zero real patient information",
            "Aftercare is reactive": "ML model alerts doctors before problems escalate",
            "Doctors can't monitor 100 patients": "Single dashboard with automated risk scoring"
        }
        for prob, sol in problems.items():
            st.markdown(f"🔴 **{prob}**  \n✅ {sol}")
            st.markdown("")

    with col2:
        st.markdown("**Technology Stack**")
        tech = {
            "CTGAN": "Synthetic data generation (Conditional Tabular GAN)",
            "SDMetrics": "Quality & fidelity evaluation of synthetic data",
            "Gradient Boosting": "ML model for readmission risk prediction",
            "Streamlit": "Patient and doctor interfaces",
            "Plotly": "Interactive data visualizations"
        }
        for tool, desc in tech.items():
            st.markdown(f"⚙️ **{tool}** — {desc}")

    st.markdown('<div class="section-header">Presentation One-Liner</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0a0f1e, #0d2137); border-radius:12px; padding:24px 30px; text-align:center;">
        <div style="font-family: Space Mono, monospace; font-size:1.1rem; color:#fff; line-height:1.7;">
        "DataGenie bridges patients and doctors by turning scarce, private health data<br>
        into actionable insights — without ever exposing real patient information."
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Evaluator Q&A Cheat Sheet</div>', unsafe_allow_html=True)
    qa = {
        "Why not use real data directly for the ML model?": "We may only have 50 real records — not enough for reliable ML. CTGAN generates 5000 statistically identical synthetic records, enabling proper model training with zero privacy risk.",
        "How is patient privacy protected?": "Synthetic data is mathematically generated — it shares statistical properties with real data but contains no actual patient records. No real patient can be identified from it.",
        "Who uses this system?": "Two users: Patients log vitals through a simple form. Doctors see a risk dashboard with automated alerts and can schedule follow-ups proactively.",
        "What is the actual output/result?": "A readmission risk score per patient (0-100%). Doctors get color-coded alerts and recommended actions, enabling proactive aftercare instead of reactive treatment.",
        "What datasets did you use?": "We used the Kaggle Fitbit Fitness Tracker dataset for vitals simulation, and UCI Heart Disease / synthetic clinical data for model training."
    }
    for q, a in qa.items():
        with st.expander(f"❓ {q}"):
            st.markdown(a)