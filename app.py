import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_engine import load_data, FEATURES
from src.model import train_and_evaluate
from src.analytics import explain_input

st.set_page_config(
    page_title="CardioRisk AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def callout(message):
    st.markdown(
        f'<div class="cardiorisk-callout">{message}</div>',
        unsafe_allow_html=True
    )

st.markdown("""
<style>
.stApp {background:#0b1220;color:#e8eef8;}
.stApp, .stApp p, .stApp span, .stApp label, .stApp li,
.stApp [data-testid="stMarkdownContainer"] {color:#e8eef8;}
[data-testid="stSidebar"] {background:#111c2e;}
[data-testid="stSidebar"] * {color:#e8eef8 !important;}
.block-container {padding-top:2rem;max-width:1450px;}
.hero {padding:28px;border-radius:18px;background:linear-gradient(115deg,#142b45,#173b50,#174b50);border:1px solid #31546b;margin-bottom:22px;}
.hero h1 {font-size:42px;margin:0;color:#f2f7ff !important;}
.hero p {color:#d7e7f7 !important;font-size:16px;margin-top:8px;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {color:#f2f7ff !important;}
.stApp [data-testid="stMetric"] {background:#142238;padding:16px;border-radius:12px;border:1px solid #35506f;}
.stApp [data-testid="stMetricLabel"] p,
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricDelta"] {color:#f2f7ff !important;}
.stApp [data-testid="stCaptionContainer"],
.stApp .small-note {color:#b8c9dc !important;}
.stApp [data-testid="stWidgetLabel"] p {color:#e8eef8 !important;}
.stApp [data-testid="stAlert"] {
    background:#17283d !important;
    border:1px solid #55718e !important;
}
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] div {
    color:#f2f7ff !important;
}
.stApp [data-testid="stDataFrame"] {color:#172033;}
.stApp button[kind="primary"],
.stApp div.stButton > button,
.stApp div[data-testid="stFormSubmitButton"] > button {
    background:#087f8c !important;
    color:#ffffff !important;
    border:1px solid #53c5ce !important;
    font-weight:700 !important;
}
.stApp button[kind="primary"] p,
.stApp div.stButton > button p,
.stApp div[data-testid="stFormSubmitButton"] > button p {
    color:#ffffff !important;
}
.stApp div.stButton > button:hover,
.stApp div[data-testid="stFormSubmitButton"] > button:hover {
    background:#0b6574 !important;
    border-color:#8be0e5 !important;
}
.stApp button[kind="secondary"] {color:#e8eef8;border:1px solid #45617f;}
.stApp [data-testid="stAlert"] {
    background:#17283d !important;
    border:1px solid #46617e !important;
}
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] div {
    color:#f2f7ff !important;
}
.stApp [data-testid="stAlert"] svg {fill:#f2f7ff !important;}
.stApp .modebar {background:rgba(20,34,56,.75) !important;}

/* GLOBAL TEXT CONTRAST */
.stApp, .stApp p, .stApp span, .stApp label,
.stApp li, .stApp div[data-testid="stMarkdownContainer"] {
    color: #e8eef8;
}

/* HEADINGS */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: #f5f8ff !important;
}

/* ALL ALERTS: INFO, WARNING, SUCCESS, ERROR */
.stApp [data-testid="stAlert"] {
    background: #172b43 !important;
    border: 1px solid #52718f !important;
    border-radius: 10px !important;
}
.stApp [data-testid="stAlert"] *,
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] div {
    color: #ffffff !important;
}
.stApp [data-testid="stAlert"] svg {
    fill: #ffffff !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #111c2e !important;
}
[data-testid="stSidebar"] * {
    color: #e8eef8 !important;
}

/* INPUT LABELS */
.stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stWidgetLabel"] p {
    color: #f2f6ff !important;
}

/* BUTTONS */
.stApp button,
.stApp button p,
.stApp [data-testid="stFormSubmitButton"] button,
.stApp [data-testid="stFormSubmitButton"] button p {
    color: #ffffff !important;
}
.stApp [data-testid="stFormSubmitButton"] button,
.stApp div.stButton button {
    background: #087f8c !important;
    border: 1px solid #53c5ce !important;
    font-weight: 700 !important;
}

/* CAPTIONS AND FOOTER */
.stApp [data-testid="stCaptionContainer"] *,
.stApp .small-note {
    color: #bdcde0 !important;
}

/* DATA TABLES: retain dark text on white cells */
.stApp [data-testid="stDataFrame"] {
    color: #172033 !important;
}

/* METRICS */
.stApp [data-testid="stMetric"] {
    background: #142238 !important;
    border: 1px solid #35506f !important;
}
.stApp [data-testid="stMetricLabel"] *,
.stApp [data-testid="stMetricValue"] {
    color: #f5f8ff !important;
}

/* PLOTLY CHART TEXT */
.stApp .js-plotly-plot .plotly text {
    fill: #e8eef8 !important;
}
.stApp .modebar {
    background: #172b43 !important;
}


.cardiorisk-callout {
    background: #172b43 !important;
    color: #ffffff !important;
    border: 1px solid #557b9e !important;
    border-radius: 10px;
    padding: 16px 18px;
    margin: 12px 0 18px;
    font-size: 15px;
    line-height: 1.65;
}
.cardiorisk-callout,
.cardiorisk-callout * {
    color: #ffffff !important;
    opacity: 1 !important;
}
.cardiorisk-callout strong {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=1800, max_entries=1, show_spinner=False)
def get_dataset():
    return load_data()

@st.cache_resource(show_spinner=False)
def get_results():
    return train_and_evaluate(get_dataset())

st.markdown("""
<div class="hero">
<h1>❤️ CardioRisk AI</h1>
<p>Explainable cardiovascular risk screening · Neural networks ·
Model benchmarking · Decision support</p>
</div>
""", unsafe_allow_html=True)

try:
    with st.spinner("Loading and validating the research dataset..."):
        df = get_dataset()
        results = get_results()
except Exception as exc:
    st.error(f"Dataset or model initialization failed: {exc}")
    st.stop()

with st.sidebar:
    st.title("CARDIORISK AI")
    st.caption("Decision Intelligence Platform")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Patient Assessment", "Model Intelligence", "About"]
    )
    st.divider()
    st.caption("Dataset: UCI Statlog Heart Disease")
    st.caption("270 records · 13 input features")
    st.caption("Data loaded in memory only")

if page == "Overview":
    st.subheader("System Overview")
    a, b, c, d = st.columns(4)
    a.metric("Dataset records", len(df))
    b.metric("Input features", len(FEATURES))
    c.metric("Models benchmarked", len(results["metrics"]))
    d.metric("Selected model", results["selected_name"])

    st.markdown("### Model performance")
    st.dataframe(
        results["metrics"].style.format({
            "Accuracy": "{:.1%}", "Precision": "{:.1%}",
            "Recall": "{:.1%}", "F1": "{:.1%}", "ROC-AUC": "{:.3f}"
        }),
        width="stretch",
        hide_index=True
    )

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            results["metrics"].melt(
                id_vars="Model",
                value_vars=["Accuracy", "Precision", "Recall", "F1"]
            ),
            x="Model", y="value", color="variable", barmode="group",
            title="Held-out test performance"
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220", yaxis_tickformat=".0%",
            font=dict(family="Arial", color="#f2f7ff", size=14),
            title_font=dict(color="#f2f7ff", size=18),
            legend=dict(font=dict(color="#e8eef8")),
            xaxis=dict(tickfont=dict(color="#e8eef8", size=12),
                       title_font=dict(color="#e8eef8")),
            yaxis=dict(tickfont=dict(color="#e8eef8", size=12),
                       title_font=dict(color="#e8eef8"),
                       tickformat=".0%")
        )
        fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220", font=dict(family="Arial", color="#f2f7ff", size=14),
        title_font=dict(color="#f2f7ff", size=18),
        xaxis=dict(tickfont=dict(color="#e8eef8", size=12),
                   title_font=dict(color="#e8eef8")),
        yaxis=dict(tickfont=dict(color="#e8eef8", size=12),
                   title_font=dict(color="#e8eef8"))
    )
    st.plotly_chart(fig, width="stretch")

    with right:
        cm = results["confusion"]
        fig = px.imshow(
            cm, text_auto=True,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["No disease", "Disease"],
            y=["No disease", "Disease"],
            title="Selected model · Confusion matrix"
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220", font=dict(family="Arial", color="#f2f7ff", size=14),
            title_font=dict(color="#f2f7ff", size=18),
            xaxis=dict(tickfont=dict(color="#e8eef8", size=12),
                       title_font=dict(color="#e8eef8")),
            yaxis=dict(tickfont=dict(color="#e8eef8", size=12),
                       title_font=dict(color="#e8eef8"))
        )
        st.plotly_chart(fig, width="stretch")

    callout(
        "The selected model is ranked by held-out recall, with ROC-AUC "
        "as a tie-breaker. Metrics are research benchmark results, "
        "not clinical validation."
    )

elif page == "Patient Assessment":
    st.subheader("Patient Risk Screening")
    callout(
        "Cardiovascular screening support: review these measurements with "
        "a qualified healthcare professional. This model cannot diagnose "
        "or rule out heart disease. Seek urgent medical care for severe "
        "or sudden symptoms."
    )

    with st.form("assessment"):
        st.markdown("#### Patient measurements")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age (years)", 18, 100,  50)
            sex = st.selectbox("Sex", [1, 0],
                               format_func=lambda x: "Male (1)" if x == 1 else "Female (0)")
            chest = st.selectbox("Chest pain type", [1, 2, 3, 4])
            bp = st.number_input("Resting blood pressure (mm Hg)", 70, 250, 130)
            chol = st.number_input("Serum cholesterol (mg/dl)", 100, 700, 240)

        with c2:
            sugar = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1])
            ecg = st.selectbox("Resting ECG category", [0, 1, 2])
            max_hr = st.number_input("Maximum heart rate", 60, 220, 150)
            angina = st.selectbox("Exercise-induced angina", [0, 1])
            oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 10.0, 1.0, 0.1)

        with c3:
            slope = st.selectbox("ST segment slope", [1, 2, 3])
            vessels = st.selectbox("Major vessels (0–3)", [0, 1, 2, 3])
            thal = st.selectbox("Thal category", [3, 6, 7])

        submitted = st.form_submit_button(
            "GENERATE SCREENING SUMMARY", width="stretch"
        )

    if submitted:
        values = {
            "age": age, "sex": sex, "chest_pain": chest,
            "resting_bp": bp, "cholesterol": chol,
            "fasting_blood_sugar": sugar, "resting_ecg": ecg,
            "max_heart_rate": max_hr, "exercise_angina": angina,
            "oldpeak": oldpeak, "slope": slope,
            "major_vessels": vessels, "thal": thal
        }
        input_df = pd.DataFrame([values], columns=FEATURES)
        model = results["selected_model"]
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = int(model.predict(input_df)[0])

        st.divider()
        st.subheader("Model output")
        x, y = st.columns(2)
        x.metric("Model classification",
                 "Positive class" if prediction else "Negative class")
        y.metric("Model score", f"{probability:.1%}")

        st.progress(probability)
        st.caption(
            "This score is not a calibrated clinical probability and "
            "must not be interpreted as an individual's actual disease risk."
        )

        st.markdown("#### Input feature context")
        explanation = explain_input(values, results["importance"])
        st.dataframe(explanation, width="stretch", hide_index=True)

        callout(
            "Discuss cardiovascular concerns and measurements with a "
            "qualified healthcare professional. Seek emergency care "
            "for severe or sudden chest pain, breathing difficulty, "
            "fainting or other urgent symptoms."
        )

elif page == "Model Intelligence":
    st.subheader("Model Intelligence & Explainability")
    st.markdown("#### Permutation feature importance")
    importance = results["importance"].copy()
    importance["Feature"] = importance["Feature"].str.replace("_", " ").str.title()
    fig = px.bar(
        importance.head(13), x="Importance", y="Feature",
        orientation="h", title="Held-out ROC-AUC permutation importance"
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220", yaxis={"categoryorder": "total ascending"}
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Five-fold cross-validation")
    cv = pd.DataFrame([
        {"Metric": key.replace("test_", "").upper(), "Mean score": value}
        for key, value in results["cv"].items()
    ])
    st.dataframe(cv.style.format({"Mean score": "{:.3f}"}),
                 width="stretch", hide_index=True)

    st.markdown("#### Model evaluation details")
    st.write(f"Selected model: **{results['selected_name']}**")
    st.write(f"Independent test observations: **{results['test_size']}**")
    st.write("Split: stratified 75% training / 25% testing.")
    st.write("Preprocessing is fitted within each training pipeline.")

elif page == "About":
    st.subheader("Project & Methodology")
    st.markdown("""
    ### The real-world problem

    Cardiovascular risk factors are distributed across measurements such as
    blood pressure, cholesterol, symptoms and heart-rate response. Reviewing
    these values together can be difficult during an initial assessment.

    ### How CardioRisk AI helps

    CardioRisk AI brings these measurements into one structured workflow.
    It checks patient inputs, generates a model-based screening flag,
    displays relevant risk indicators and supports appropriate follow-up.

    ### End-to-end workflow

    1. Enter available patient measurements.
    2. Review the model's screening output and score.
    3. Examine the input-variable context.
    4. Review model performance and limitations.
    5. Use the information to support discussion with a healthcare professional.

    ### Practical safeguards

    - A positive result indicates a model screening flag, not a diagnosis.
    - A negative result does not rule out cardiovascular disease.
    - Do not use this tool to prescribe, change treatment or delay care.
    - Severe or sudden chest pain, breathing difficulty or fainting requires
      immediate medical attention.

    ### Technology and implementation

    - UCI Statlog Heart Disease dataset: 270 records, 13 input variables.
    - Neural Network, Logistic Regression and Random Forest.
    - Stratified holdout evaluation and five-fold cross-validation.
    - Precision, recall, F1, ROC-AUC and confusion matrix.
    - Permutation-based feature importance.
    - Patient entries are not stored in a patient database.

    ### Deployment readiness

    This version demonstrates a screening and follow-up workflow. It has not
    undergone clinical validation, external validation on contemporary
    patient populations, or clinical calibration. Real healthcare deployment
    requires clinical validation, privacy controls, governance and
    healthcare-professional oversight.
    """)
    st.download_button(
        "Export model benchmark (CSV)",
        results["metrics"].to_csv(index=False),
        "cardiorisk_model_benchmark.csv",
        "text/csv"
    )

st.divider()
st.markdown(
    '<p class="small-note">CARDIORISK AI · Cardiovascular Screening & Follow-up Support · '
    'Decision-support tool only — not a diagnosis or substitute for clinical assessment.</p>',
    unsafe_allow_html=True
)
