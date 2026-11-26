from pathlib import Path
import pickle, json, subprocess, sys
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SmartAir | Air Quality ML", page_icon="🌍", layout="wide")
st.title("🌍 SmartAir")
st.subheader("Explainable Air Quality Prediction & Pollution Insights")
st.caption("Classroom ML research prototype • UCI Air Quality dataset • Prediction target: CO(GT)")

MODEL_PATH=Path("artifacts/smartair_model.pkl")
RESULTS_PATH=Path("artifacts/model_comparison.csv")
META_PATH=Path("artifacts/metadata.json")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        with st.spinner("Training the ML models for the first run. This can take a few minutes..."):
            result=subprocess.run([sys.executable,"train_model.py"],capture_output=True,text=True)
            if result.returncode != 0:
                st.error("Model training failed. Check the error below.")
                st.code(result.stderr[-4000:])
                st.stop()
    with open(MODEL_PATH,"rb") as f:
        return pickle.load(f)

bundle=load_model()
model=bundle["model"]
features=bundle["features"]
target=bundle["target"]
meta=json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
tabs=st.tabs(["Predict","Model performance","About & methodology"])

with tabs[0]:
    st.markdown("### Enter environmental measurements")
    st.info("Use realistic values from the dataset range. This model predicts the dataset's CO(GT) measurement; it is not an official AQI calculator.")
    defaults={
        "T":20.0,"RH":50.0,"AH":1.0,"hour":12,"month":6,"day_of_week":2,
        "PT08.S2(NMHC)":900.0,"PT08.S3(NOx)":900.0,"PT08.S4(NO2)":1500.0,
        "PT08.S5(O3)":1000.0,"NOx(GT)":150.0,"NO2(GT)":100.0,"C6H6(GT)":8.0
    }
    values={}
    cols=st.columns(3)
    for i, feature in enumerate(features):
        with cols[i%3]:
            values[feature]=st.number_input(feature, value=float(defaults.get(feature,0.0)),
                                           key=f"input_{feature}")
    if st.button("Predict CO concentration",type="primary"):
        input_df=pd.DataFrame([values],columns=features)
        prediction=float(model.predict(input_df)[0])
        st.metric("Predicted CO(GT)",f"{prediction:.2f}")
        if prediction < 2:
            st.success("Lower predicted CO measurement within this dataset's scale.")
        elif prediction < 5:
            st.warning("Moderate predicted CO measurement. Interpret against the dataset and relevant standards.")
        else:
            st.error("Higher predicted CO measurement. This is a model estimate, not a health or regulatory alert.")
        st.caption("Predictions are estimates from historical data and should not be used for medical, emergency, or official air-quality decisions.")

with tabs[1]:
    st.markdown("### Held-out test-set comparison")
    if RESULTS_PATH.exists():
        results=pd.read_csv(RESULTS_PATH)
        st.dataframe(results.round(3),use_container_width=True,hide_index=True)
        st.bar_chart(results.set_index("Model")[["MAE","RMSE"]])
        st.markdown("**Interpretation:** lower MAE/RMSE indicates smaller prediction errors; R² closer to 1 indicates better fit.")
        st.write("Selected model:",meta.get("best_model","See comparison table"))
        st.write("Rows:",meta.get("rows_used","-")," • Training:",meta.get("train_rows","-")," • Test:",meta.get("test_rows","-"))
        if meta.get("best_params"):
            st.json(meta["best_params"])
    else:
        st.warning("Run `python train_model.py` locally first, or wait for automatic first-run training.")

with tabs[2]:
    st.markdown("""
    **Problem:** Explore whether supervised machine-learning algorithms can estimate the measured CO(GT) value from environmental and sensor inputs.

    **Dataset:** UCI Air Quality dataset. Original hourly observations from an urban air-monitoring setting. Missing sensor readings are encoded as -200 in the original data and are treated as missing.

    **Workflow:** dataset acquisition → cleaning → chronological train/test split → model training → hyperparameter tuning → evaluation → interactive prediction.

    **Algorithms:** Linear Regression, Decision Tree, Random Forest, Support Vector Regression, K-Nearest Neighbors, and tuned Random Forest.

    **Evaluation:** MAE, RMSE, and R² on the held-out final period.

    **Limitations:** Historical dataset is from a specific location/time; model generalizes only to similar data distributions. CO(GT) is a sensor measurement, not the full AQI. No live sensor feed is connected.
    """)
    st.write("Model inputs:",", ".join(features))
    st.write("Output:",target)
