# ── IMPORTS ───────────────────────────────────────────────────────────────
import streamlit as st
import numpy as np
import pandas as pd
import pickle
import shap
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ── LOAD TRAINED MODEL ────────────────────────────────────────────────────
@st.cache_resource   # loads once, stays in memory
def load_model():
    with open('models/diabetes.pkl', 'rb') as f:
        return pickle.load(f)

artifact = load_model()
scaler      = artifact['scaler']
xgb         = artifact['xgb']
lr          = artifact['lr']
rf          = artifact['rf']
explainer   = artifact['explainer']
feature_cols= artifact['feature_cols']
results     = artifact['results']

# ── PAGE SETUP ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩸",
    layout="wide"
)

# ── HEADER ────────────────────────────────────────────────────────────────
st.title("🩸 Diabetes Risk Prediction System")
st.markdown("Enter patient clinical values below to predict diabetes risk with AI explanation.")
st.markdown("---")

# ── SIDEBAR — MODEL SELECTOR ──────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["XGBoost (Best)", "Random Forest", "Logistic Regression"]
)
model_map = {
    "XGBoost (Best)":       xgb,
    "Random Forest":         rf,
    "Logistic Regression":   lr
}
selected_model = model_map[model_choice]

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Performance")
for name, r in results.items():
    st.sidebar.markdown(f"**{name}**")
    st.sidebar.markdown(f"Accuracy: `{r['accuracy']}%` | AUC: `{r['auc']}`")
    st.sidebar.markdown("---")

# ── PATIENT INPUT FORM ────────────────────────────────────────────────────
st.subheader("👤 Patient Clinical Data")

col1, col2, col3, col4 = st.columns(4)

with col1:
    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0, max_value=20,
        value=3, step=1,
        help="Number of times pregnant"
    )
    insulin = st.number_input(
        "Insulin (μU/mL)",
        min_value=0, max_value=846,
        value=80, step=1,
        help="2-Hour serum insulin"
    )

with col2:
    glucose = st.number_input(
        "Glucose (mg/dL)",
        min_value=40, max_value=250,
        value=120, step=1,
        help="Plasma glucose concentration"
    )
    bmi = st.number_input(
        "BMI (kg/m²)",
        min_value=10.0, max_value=70.0,
        value=32.0, step=0.1,
        help="Body Mass Index"
    )

with col3:
    blood_pressure = st.number_input(
        "Blood Pressure (mmHg)",
        min_value=30, max_value=130,
        value=72, step=1,
        help="Diastolic blood pressure"
    )
    dpf = st.number_input(
        "Diabetes Pedigree",
        min_value=0.05, max_value=2.42,
        value=0.47, step=0.01,
        help="Diabetes pedigree function (family history score)"
    )

with col4:
    skin_thickness = st.number_input(
        "Skin Thickness (mm)",
        min_value=0, max_value=100,
        value=23, step=1,
        help="Triceps skin fold thickness"
    )
    age = st.number_input(
        "Age (years)",
        min_value=18, max_value=90,
        value=33, step=1,
        help="Patient age"
    )

st.markdown("---")

# ── PREDICT BUTTON ────────────────────────────────────────────────────────
predict_clicked = st.button("⚡ Predict Diabetes Risk", use_container_width=True)

if predict_clicked:

    # 1. Package inputs into array
    input_data = np.array([[
        pregnancies, glucose, blood_pressure,
        skin_thickness, insulin, bmi, dpf, age
    ]])

    # 2. Scale using the same scaler from training
    input_scaled = scaler.transform(input_data)

    # 3. Get prediction and probability
    probability = selected_model.predict_proba(input_scaled)[0][1]
    risk_pct    = round(probability * 100, 1)

    # 4. Determine risk category
    if risk_pct < 35:
        risk_label = "Low Risk"
        risk_color = "green"
        advice = "Patient parameters look healthy. Recommend routine annual checkup and maintaining a balanced lifestyle."
    elif risk_pct < 65:
        risk_label = "Medium Risk"
        risk_color = "orange"
        advice = "Elevated risk detected. Recommend lifestyle changes, dietary review, and follow-up in 3 months."
    else:
        risk_label = "High Risk"
        risk_color = "red"
        advice = "High risk — immediate clinical evaluation advised. Refer to endocrinologist for full diagnostic workup."

    # ── RESULTS SECTION ───────────────────────────────────────────────────
    st.markdown("## 📋 Prediction Results")

    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        st.metric(
            label="Risk Score",
            value=f"{risk_pct}%",
        )

    with res_col2:
        st.metric(
            label="Risk Category",
            value=risk_label
        )

    with res_col3:
        st.metric(
            label="Model Used",
            value=model_choice.split(" ")[0]
        )

    # Colour coded result box
    if risk_color == "green":
        st.success(f"✅ {risk_label} — {risk_pct}% probability of diabetes")
    elif risk_color == "orange":
        st.warning(f"⚠️ {risk_label} — {risk_pct}% probability of diabetes")
    else:
        st.error(f"🚨 {risk_label} — {risk_pct}% probability of diabetes")

    st.info(f"💡 Clinical Advice: {advice}")

    # ── GAUGE CHART ───────────────────────────────────────────────────────
    st.markdown("### 🎯 Risk Gauge")

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        number={'suffix': '%', 'font': {'size': 40}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar':  {'color': risk_color},
            'steps': [
                {'range': [0,  35], 'color': '#d4edda'},   # green zone
                {'range': [35, 65], 'color': '#fff3cd'},   # amber zone
                {'range': [65,100], 'color': '#f8d7da'},   # red zone
            ],
            'threshold': {
                'line':  {'color': 'black', 'width': 3},
                'value': risk_pct
            }
        },
        title={'text': "Diabetes Risk Score"}
    ))
    fig_gauge.update_layout(height=300, margin=dict(t=50, b=0, l=40, r=40))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # ── SHAP EXPLANATION ──────────────────────────────────────────────────
    st.markdown("### 🔬 Why This Prediction? (SHAP Explanation)")
    st.markdown("Each bar shows how much that feature **pushed the risk up** (red) or **pushed it down** (green).")

    try:
        shap_values = explainer.shap_values(input_scaled)

        # Handle different shap output shapes
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif shap_values.ndim == 3:
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0]

        # Build a clean dataframe for display
        patient_values = [pregnancies, glucose, blood_pressure,
                          skin_thickness, insulin, bmi, dpf, age]

        shap_df = pd.DataFrame({
            'Feature':       feature_cols,
            'Patient Value': patient_values,
            'SHAP Value':    sv
        })
        shap_df['Abs'] = shap_df['SHAP Value'].abs()
        shap_df = shap_df.sort_values('Abs', ascending=True)

        # Colors — red = increases risk, green = decreases risk
        colors = ['#ef4444' if v > 0 else '#22c55e'
                  for v in shap_df['SHAP Value']]

        fig_shap = go.Figure(go.Bar(
            x=shap_df['SHAP Value'],
            y=shap_df['Feature'],
            orientation='h',
            marker_color=colors,
            text=[f"{v:+.3f}" for v in shap_df['SHAP Value']],
            textposition='outside'
        ))
        fig_shap.add_vline(x=0, line_color='gray', line_width=1)
        fig_shap.update_layout(
            title="SHAP Feature Contributions",
            xaxis_title="SHAP Value (negative = lowers risk, positive = raises risk)",
            yaxis_title="Feature",
            height=400,
            margin=dict(l=20, r=80, t=40, b=40)
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        # Plain english explanation
        st.markdown("#### 📝 Plain English Explanation")
        top3 = shap_df.sort_values('Abs', ascending=False).head(3)
        for _, row in top3.iterrows():
            direction = "increased" if row['SHAP Value'] > 0 else "decreased"
            arrow     = "🔴" if row['SHAP Value'] > 0 else "🟢"
            st.markdown(
                f"{arrow} **{row['Feature']}** = `{row['Patient Value']}` "
                f"→ {direction} the risk score by `{abs(row['SHAP Value']):.3f}`"
            )

    except Exception as e:
        st.warning(f"SHAP explanation unavailable: {e}")

    # ── MODEL COMPARISON TABLE ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Model Comparison Table")

    comparison_df = pd.DataFrame([
        {
            'Model':    name,
            'Accuracy': f"{r['accuracy']}%",
            'F1-Score': f"{r['f1']}%",
            'AUC-ROC':  r['auc'],
            'Best':     '⭐' if name == 'Random Forest' else ''
        }
        for name, r in results.items()
    ])
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
