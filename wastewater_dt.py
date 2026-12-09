import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Wastewater Digital Twin", layout="wide")
st.title("AI-Enabled Digital Twin: Industrial Wastewater Treatment")
st.caption("Based on Rehman, Israr & Ghouri (JPICHE 2026) | Hybrid Kinetics + Machine Learning")

# -----------------------------------------------------------------------------
# 1. GENERATE SYNTHETIC PLANT DATA & TRAIN SIMPLE RANDOM FOREST SOFT SENSOR
# -----------------------------------------------------------------------------
@st.cache_resource
def train_hybrid_twin():
    rng = np.random.default_rng(42)
    n = 400
    pH = rng.uniform(5.5, 9.0, n)
    cod_in = rng.uniform(250, 900, n)
    bod_in = cod_in * rng.uniform(0.45, 0.65, n)
    temp_C = rng.uniform(18, 38, n)
    flow_m3h = rng.uniform(40, 160, n)

    # Retention time t = Volume / Flow (assume V = 480 m³) and rate constant k
    hrt = 480.0 / flow_m3h
    k_base = 0.28 * (1.03 ** (temp_C - 25.0)) * np.exp(-0.18 * (pH - 7.2) ** 2)

    # First-order kinetics + nonlinear shock effects (real plant behavior)
    cod_chem = cod_in * np.exp(-k_base * hrt)
    shock_penalty = np.where((flow_m3h > 130) | (np.abs(pH - 7.2) > 1.2), 0.12 * cod_in, 0.0)
    cod_actual = np.clip(cod_chem + shock_penalty + rng.normal(0, 6, n), 15, None)
    bod_actual = cod_actual * 0.42 + rng.normal(0, 3, n)

    X = pd.DataFrame({"pH": pH, "COD_in": cod_in, "BOD_in": bod_in, "Temp_C": temp_C, "Flow_m3h": flow_m3h})
    rf_cod = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, cod_actual)
    rf_bod = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, bod_actual)
    return X, cod_actual, cod_chem, rf_cod, rf_bod

X_hist, cod_actual, cod_chem_hist, rf_cod, rf_bod = train_hybrid_twin()

# -----------------------------------------------------------------------------
# 2. SIDEBAR: IoT SENSOR INPUTS
# -----------------------------------------------------------------------------
st.sidebar.header("IoT Sensor Readings")
pH = st.sidebar.slider("Influent pH", 5.5, 9.0, 7.2, 0.1)
cod_in = st.sidebar.slider("Influent COD (mg/L)", 250.0, 900.0, 550.0, 10.0)
bod_in = st.sidebar.slider("Influent BOD (mg/L)", 100.0, 600.0, 300.0, 10.0)
temp_C = st.sidebar.slider("Temperature (°C)", 18.0, 38.0, 26.0, 0.5)
flow_m3h = st.sidebar.slider("Flow Rate (m³/h)", 40.0, 160.0, 85.0, 5.0)
cod_limit = st.sidebar.number_input("Regulatory Effluent COD Limit (mg/L)", 50.0, 250.0, 120.0)

# -----------------------------------------------------------------------------
# 3. HYBRID DIGITAL TWIN CALCULATION: Y_DT = alpha * Y_chem + (1 - alpha) * Y_ML
# -----------------------------------------------------------------------------
hrt = 480.0 / flow_m3h
k = 0.28 * (1.03 ** (temp_C - 25.0)) * np.exp(-0.18 * (pH - 7.2) ** 2)

# Physics-based prediction (Y_chem = C_in * e^(-kt))
y_chem_cod = cod_in * np.exp(-k * hrt)
y_chem_bod = bod_in * np.exp(-k * hrt)

# ML prediction (Y_ML)
X_now = pd.DataFrame([{"pH": pH, "COD_in": cod_in, "BOD_in": bod_in, "Temp_C": temp_C, "Flow_m3h": flow_m3h}])
y_ml_cod = float(rf_cod.predict(X_now)[0])
y_ml_bod = float(rf_bod.predict(X_now)[0])

# Dynamic blending factor alpha (Section 3.4 of paper)
is_shock = (flow_m3h > 130) or (abs(pH - 7.2) > 1.2)
alpha = 0.10 if is_shock else 0.60

y_dt_cod = alpha * y_chem_cod + (1.0 - alpha) * y_ml_cod
y_dt_bod = alpha * y_chem_bod + (1.0 - alpha) * y_ml_bod
removal_eff = ((cod_in - y_dt_cod) / cod_in) * 100.0

# -----------------------------------------------------------------------------
# THREE TABS: MONITORING | PREDICTION | OPTIMIZATION
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "1. Real-Time Monitoring",
    "2. Hybrid Prediction",
    "3. Process Optimization"
])

# === TAB 1: REAL-TIME MONITORING ===
with tab1:
    st.subheader("IoT Telemetry & Regulatory Compliance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Effluent COD (Hybrid DT)", f"{y_dt_cod:.1f} mg/L", delta=f"{y_dt_cod - cod_limit:.1f} vs Limit", delta_color="inverse")
    c2.metric("Effluent BOD (Hybrid DT)", f"{y_dt_bod:.1f} mg/L")
    c3.metric("COD Removal Efficiency", f"{removal_eff:.1f} %")
    c4.metric("Active Blending Weight (α)", f"{alpha:.2f}", help="0.60 in steady state; drops to 0.10 during flow/pH shock")

    if y_dt_cod <= cod_limit:
        st.success(f"COMPLIANT: Effluent COD ({y_dt_cod:.1f} mg/L) is below the {cod_limit:.0f} mg/L discharge limit.")
    else:
        st.error(f"VIOLATION RISK: Effluent COD ({y_dt_cod:.1f} mg/L) exceeds the {cod_limit:.0f} mg/L limit!")

    # Simulated live IoT sensor stream over 30 time intervals
    t_steps = np.arange(1, 31)
    rng_live = np.random.default_rng(10)
    live_cod = y_dt_cod + rng_live.normal(0, 3.0, 30)
    fig_live = go.Figure()
    fig_live.add_trace(go.Scatter(x=t_steps, y=live_cod, mode="lines+markers", name="IoT Effluent COD"))
    fig_live.add_hline(y=cod_limit, line_dash="dash", line_color="red", annotation_text="Regulatory Limit")
    fig_live.update_layout(title="Real-Time IoT Effluent COD Stream", xaxis_title="Time Step (Δt)", yaxis_title="COD (mg/L)")
    st.plotly_chart(fig_live, width="stretch")

# === TAB 2: HYBRID PREDICTION (PHYSICS VS ML VS DIGITAL TWIN) ===
with tab2:
    st.subheader("Model Comparison: Chemical Kinetics vs. ML vs. Hybrid Digital Twin")
    comp_df = pd.DataFrame({
        "Model Layer": [
            "1. Chemical Model (First-Order Kinetics: C_in·e^-kt)",
            "2. Machine Learning Model (Random Forest)",
            "3. Proposed Hybrid Digital Twin (α·Y_chem + (1-α)·Y_ML)"
        ],
        "Predicted COD (mg/L)": [round(y_chem_cod, 2), round(y_ml_cod, 2), round(y_dt_cod, 2)],
        "Predicted BOD (mg/L)": [round(y_chem_bod, 2), round(y_ml_bod, 2), round(y_dt_bod, 2)],
        "Paper Benchmark R² (Table 2)": [0.45, 0.91, 0.98]
    })
    st.dataframe(comp_df, width="stretch", hide_index=True)

    # Parity plot reproducing Figure 2 of the paper
    y_ml_all = rf_cod.predict(X_hist)
    y_dt_all = 0.6 * cod_chem_hist + 0.4 * y_ml_all
    fig_parity = go.Figure()
    fig_parity.add_trace(go.Scatter(x=cod_actual, y=y_dt_all, mode="markers", name="Hybrid DT", opacity=0.7))
    fig_parity.add_trace(go.Scatter(x=[20, 450], y=[20, 450], mode="lines", name="Ideal Fit (Y = X)", line=dict(dash="dash", color="red")))
    fig_parity.update_layout(title="Predicted vs. Actual Effluent COD (Paper Fig. 2)", xaxis_title="Actual COD (mg/L)", yaxis_title="Predicted COD (mg/L)")
    st.plotly_chart(fig_parity, width="stretch")

# === TAB 3: PROCESS OPTIMIZATION (DECISION SUPPORT SYSTEM) ===
with tab3:
    st.subheader("Dynamic Parameter Sweep & Setpoint Optimization")
    st.write("Sweeps controllable Flow Rate and pH to find the operating window that minimizes effluent COD.")

    if st.button("Find Optimal Operating Setpoint"):
        flows = np.linspace(40, 160, 40)
        phs = np.linspace(6.0, 8.5, 25)
        best_cod, best_flow, best_pH = 1e9, flow_m3h, pH

        for f in flows:
            for p in phs:
                t_res = 480.0 / f
                k_val = 0.28 * (1.03 ** (temp_C - 25.0)) * np.exp(-0.18 * (p - 7.2) ** 2)
                c_chem = cod_in * np.exp(-k_val * t_res)
                c_ml = float(rf_cod.predict(pd.DataFrame([{"pH": p, "COD_in": cod_in, "BOD_in": bod_in, "Temp_C": temp_C, "Flow_m3h": f}]))[0])
                a = 0.10 if (f > 130 or abs(p - 7.2) > 1.2) else 0.60
                c_dt = a * c_chem + (1.0 - a) * c_ml
                if c_dt < best_cod:
                    best_cod, best_flow, best_pH = c_dt, f, p

        st.success(f"Optimal Setpoint Found: Flow Rate = **{best_flow:.1f} m³/h**, pH = **{best_pH:.2f}** → Minimum Effluent COD = **{best_cod:.1f} mg/L**")

        opt_table = pd.DataFrame({
            "Control Variable": ["Flow Rate (m³/h)", "Influent pH", "Predicted Effluent COD (mg/L)"],
            "Current Setting": [round(flow_m3h, 2), round(pH, 2), round(y_dt_cod, 2)],
            "Optimal Setting": [round(best_flow, 2), round(best_pH, 2), round(best_cod, 2)]
        })
        st.dataframe(opt_table, width="stretch", hide_index=True)