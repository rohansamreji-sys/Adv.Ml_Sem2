"""Lab 6 – MLP breast-cancer classifier (Streamlit app)
Rohan Sam Reji | Reg. No: 2648544
Run:  streamlit run Rohan_544_Lab6_app.py   (keep the saved model files in the same folder)
"""
import os, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import streamlit as st
import joblib, tensorflow as tf
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="MLP Breast Cancer Classifier", page_icon="🧠", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(HERE, f)

@st.cache_resource
def load_all():
    model = tf.keras.models.load_model(P("Rohan_544_Lab6_model.keras"))
    scaler = joblib.load(P("Rohan_544_Lab6_scaler.joblib"))
    res = json.load(open(P("Rohan_544_Lab6_results.json")))
    X, y = np.load(P("Rohan_544_Lab6_Xtest.npy")), np.load(P("Rohan_544_Lab6_ytest.npy"))
    return model, scaler, res, X, y

model, scaler, res, X_test, y_test = load_all()
names = list(load_breast_cancer().feature_names)

st.title("Multilayer Perceptron: Breast Cancer Diagnosis")
st.caption("Lab Exercise 6 · MAI511-2 Advanced Machine Learning · Rohan Sam Reji · Reg. No 2648544")
st.info("Educational demo only. It is not a medical device and must not be used for real diagnosis.")

tab1, tab2, tab3, tab4 = st.tabs(["Architecture", "Training", "Performance", "Try a prediction"])

with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Network: 30 → 16 → 8 → 1")
        st.markdown("- **Hidden layers:** ReLU\n- **Output:** Sigmoid (probability of *benign*)\n"
                    "- **Loss:** binary cross-entropy · **Optimizer:** Adam")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total parameters", res["total_params"]); m2.metric("Trainable", res["total_params"]); m3.metric("Non-trainable", 0)
    with c2:
        st.subheader("Parameters per Dense layer")
        st.dataframe(pd.DataFrame(res["layer_table"]), hide_index=True)
        st.latex(r"\text{Params}=(\text{inputs}\times\text{neurons})+\text{biases}")
        st.write("496 + 136 + 9 = **641**")

with tab2:
    h = pd.DataFrame(res["history"])
    c1, c2 = st.columns(2)
    c1.subheader("Loss"); c1.line_chart(h[["loss", "val_loss"]])
    c2.subheader("Accuracy"); c2.line_chart(h[["accuracy", "val_accuracy"]])
    st.caption(f"Trained for {len(h)} epochs (early stopping on validation loss).")

with tab3:
    m = res["metrics"]; cols = st.columns(5)
    for col, (k, v) in zip(cols, list(m.items()) + [("ROC AUC", res["auc"])]):
        col.metric(k, f"{v:.3f}")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion matrix")
        fig, ax = plt.subplots(figsize=(4, 3.4))
        sns.heatmap(res["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["malignant", "benign"], yticklabels=["malignant", "benign"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); st.pyplot(fig)
    with c2:
        st.subheader("Activation / architecture experiments")
        st.dataframe(pd.DataFrame(res["experiments"]).set_index("Model"))

with tab4:
    st.write("Pick a patient from the held-out **test set**, optionally adjust key measurements, and see the model's output.")
    idx = st.slider("Test sample", 0, len(X_test) - 1, 0)
    row = X_test[idx].copy()
    key = ["mean radius", "mean texture", "mean area", "mean concavity", "worst radius"]
    cols = st.columns(len(key))
    for c, f in zip(cols, key):
        j = names.index(f); lo, hi = float(X_test[:, j].min()), float(X_test[:, j].max())
        row[j] = c.slider(f, lo, hi, float(row[j]), key=f"{f}_{idx}")
    prob = float(model.predict(scaler.transform(row.reshape(1, -1)), verbose=0)[0, 0])
    label = "Benign" if prob >= 0.5 else "Malignant"
    actual = "Benign" if y_test[idx] == 1 else "Malignant"
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted class", label); c2.metric("P(benign)", f"{prob:.3f}"); c3.metric("Actual label (unedited sample)", actual)
    st.progress(prob)
