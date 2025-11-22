import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import json

st.set_page_config(page_title="Segmentation", page_icon="🎯")

@st.cache_resource
def load_pipe_and_artifacts():
    base = Path(__file__).resolve().parents[1]
    pipe = joblib.load(base / "artifacts" / "cluster_model.joblib") 
    prepr = pipe.named_steps["preprocess"]
    num_cols, cat_cols = [], []
    for name, trans, cols in prepr.transformers_:
        if name == "num_pipe":
            num_cols = list(cols)
        elif name == "cat_pipe":
            cat_cols = list(cols)

    # optional artifacts
    labels_path = base / "artifacts" / "cluster_labels.json"
    profiles_path = base / "artifacts" / "cluster_profiles.csv"

    labels_map = json.load(open(labels_path, "r", encoding="utf-8")) if labels_path.exists() else {}

    profiles = None
    if profiles_path.exists():
        profiles = pd.read_csv(profiles_path)  # cluster column may be index or column
        if "cluster" in profiles.columns:
            profiles = profiles.set_index("cluster")

    return base, pipe, num_cols, cat_cols, labels_map, profiles

base, pipe, num_cols, cat_cols, labels_map, profiles = load_pipe_and_artifacts()

st.title("K-Means Segmentation")

with st.form("f"):
    st.subheader("Numeric")
    num_inputs = {c: st.number_input(c, value=0.0) for c in num_cols}
    st.subheader("Categorical")
    cat_inputs = {c: st.text_input(c, value="") for c in cat_cols}
    ok = st.form_submit_button("Predict")

if ok:
    row = {**num_inputs, **cat_inputs}
    x = pd.DataFrame([row], columns=[*num_cols, *cat_cols])  

    try:
        cluster_id = int(pipe.predict(x)[0]) 
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    # label
    name = labels_map.get(str(cluster_id), labels_map.get(cluster_id, f"Кластер {cluster_id}"))
    st.success(f"Сегмент: **{name}**  (id={cluster_id})")

