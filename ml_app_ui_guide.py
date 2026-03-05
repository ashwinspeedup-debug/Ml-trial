"""
Streamlit ML App UI - Complete Template & Guide
================================================
Run with: streamlit run ml_app_ui_guide.py
Install:  pip install streamlit pandas numpy scikit-learn plotly seaborn
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder
import io

# ──────────────────────────────────────────────────────────────────────────────
# 1. PAGE CONFIG  (must be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML App UI Guide",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# 2. SESSION STATE INITIALISATION
# ──────────────────────────────────────────────────────────────────────────────
defaults = {
    "model": None,
    "trained": False,
    "X_test": None,
    "y_test": None,
    "df": None,
    "target_col": None,
    "feature_cols": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ──────────────────────────────────────────────────────────────────────────────
# 3. CACHING HELPERS
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_sample_data():
    """Generate a synthetic classification dataset."""
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame({
        "age":       rng.integers(18, 70, n),
        "income":    rng.integers(20, 200, n),
        "score":     rng.uniform(0, 1, n).round(3),
        "tenure":    rng.integers(0, 20, n),
        "purchases": rng.integers(0, 50, n),
        "label":     rng.choice(["Churn", "Retain"], n),
    })
    return df


@st.cache_data
def parse_uploaded_csv(raw_bytes):
    return pd.read_csv(io.BytesIO(raw_bytes))


@st.cache_resource
def get_model(model_name, **kwargs):
    """Return a fresh (untrained) sklearn estimator."""
    models = {
        "Random Forest":       RandomForestClassifier(**kwargs),
        "Gradient Boosting":   GradientBoostingClassifier(**kwargs),
        "SVM":                 SVC(probability=True, **kwargs),
    }
    return models[model_name]


# ──────────────────────────────────────────────────────────────────────────────
# 4. SIDEBAR  ── controls live here
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 ML App")
    st.caption("A complete UI design template")
    st.divider()

    # --- Data source ---
    st.subheader("📁 Data")
    data_source = st.radio("Source", ["Sample dataset", "Upload CSV"], horizontal=True)

    uploaded_file = None
    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    st.divider()

    # --- Model selection ---
    st.subheader("⚙️ Model")
    model_name = st.selectbox("Algorithm", ["Random Forest", "Gradient Boosting", "SVM"])

    with st.expander("Hyperparameters"):
        if model_name in ("Random Forest", "Gradient Boosting"):
            n_estimators = st.slider("n_estimators", 10, 500, 100, step=10)
            max_depth    = st.slider("max_depth", 1, 20, 5)
            model_kwargs = {"n_estimators": n_estimators, "max_depth": max_depth,
                            "random_state": 42}
        else:  # SVM
            C       = st.select_slider("C (regularization)", [0.01, 0.1, 1, 10, 100], value=1)
            kernel  = st.selectbox("Kernel", ["rbf", "linear", "poly"])
            model_kwargs = {"C": C, "kernel": kernel}

    test_size  = st.slider("Test split %", 10, 40, 20) / 100
    st.divider()

    train_btn = st.button("🚀 Train Model", use_container_width=True, type="primary")

    # Persistent status badge
    if st.session_state.trained:
        st.success("✅ Model trained")
    else:
        st.warning("⏳ Not trained yet")


# ──────────────────────────────────────────────────────────────────────────────
# 5. MAIN AREA  ── tabs separate workflow stages
# ──────────────────────────────────────────────────────────────────────────────
tab_data, tab_train, tab_results, tab_predict = st.tabs([
    "📁 Data Explorer",
    "🏋️ Train",
    "📊 Results",
    "🔮 Predict",
])


# ── TAB 1 · DATA EXPLORER ────────────────────────────────────────────────────
with tab_data:
    st.header("Data Explorer")

    # Load data
    if data_source == "Sample dataset":
        df = load_sample_data()
        st.info("Using built-in synthetic churn dataset (300 rows).")
    elif uploaded_file is not None:
        df = parse_uploaded_csv(uploaded_file.read())
        st.success(f"Loaded **{uploaded_file.name}** — {df.shape[0]} rows, {df.shape[1]} cols")
    else:
        st.warning("Upload a CSV file or switch to the sample dataset.")
        st.stop()

    st.session_state.df = df

    # Column picker
    all_cols = df.columns.tolist()
    col1, col2 = st.columns([1, 2])
    with col1:
        target_col = st.selectbox("🎯 Target column", all_cols, index=len(all_cols) - 1)
        feature_cols = st.multiselect(
            "📌 Feature columns",
            [c for c in all_cols if c != target_col],
            default=[c for c in all_cols if c != target_col],
        )
        st.session_state.target_col  = target_col
        st.session_state.feature_cols = feature_cols

    with col2:
        st.dataframe(df.head(20), use_container_width=True)

    st.divider()

    # Summary statistics & distributions
    st.subheader("Descriptive Statistics")
    st.dataframe(df[feature_cols].describe().T.style.background_gradient(cmap="Blues"),
                 use_container_width=True)

    st.subheader("Feature Distributions")
    num_cols = df[feature_cols].select_dtypes(include="number").columns.tolist()
    if num_cols:
        chosen = st.selectbox("Column to plot", num_cols)
        fig = px.histogram(df, x=chosen, color=target_col, barmode="overlay",
                           template="plotly_dark", nbins=30,
                           title=f"Distribution of {chosen}")
        st.plotly_chart(fig, use_container_width=True)


# ── TAB 2 · TRAIN ─────────────────────────────────────────────────────────────
with tab_train:
    st.header("Model Training")

    if not st.session_state.feature_cols:
        st.warning("Go to **Data Explorer** and select feature columns first.")
        st.stop()

    df          = st.session_state.df
    target_col  = st.session_state.target_col
    feature_cols = st.session_state.feature_cols

    # Encode target if categorical
    y_raw = df[target_col]
    if y_raw.dtype == object:
        le = LabelEncoder()
        y  = le.fit_transform(y_raw)
        st.caption(f"Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    else:
        y = y_raw.values

    X = df[feature_cols].select_dtypes(include="number")

    col_info, col_btn = st.columns([3, 1])
    with col_info:
        st.markdown(f"""
        | | |
        |---|---|
        | **Algorithm** | {model_name} |
        | **Features** | {len(X.columns)} numeric columns |
        | **Samples** | {len(X)} total → {int(len(X)*(1-test_size))} train / {int(len(X)*test_size)} test |
        | **Test split** | {int(test_size*100)}% |
        """)

    if train_btn or st.button("▶ Train now", key="train_main"):
        with st.spinner(f"Training {model_name}…"):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            clf = get_model(model_name, **model_kwargs)
            clf.fit(X_train, y_train)

            st.session_state.model  = clf
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.trained = True

        st.success("✅ Training complete! Head to the **Results** tab.")
        st.balloons()


# ── TAB 3 · RESULTS ───────────────────────────────────────────────────────────
with tab_results:
    st.header("Evaluation Results")

    if not st.session_state.trained:
        st.info("Train a model first (see the **Train** tab).")
        st.stop()

    clf    = st.session_state.model
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted")
    auc  = roc_auc_score(y_test, y_prob)

    # ── Key metrics ──
    m1, m2, m3 = st.columns(3)
    m1.metric("🎯 Accuracy",  f"{acc:.1%}")
    m2.metric("📐 F1 Score",  f"{f1:.3f}")
    m3.metric("📈 AUC-ROC",   f"{auc:.3f}")

    st.divider()
    col_cm, col_fi = st.columns(2)

    # Confusion matrix
    with col_cm:
        st.subheader("Confusion Matrix")
        cm  = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig, use_container_width=True)

    # Feature importance (tree-based only)
    with col_fi:
        st.subheader("Feature Importance")
        if hasattr(clf, "feature_importances_"):
            fi = pd.DataFrame({
                "feature":   X_test.columns,
                "importance": clf.feature_importances_,
            }).sort_values("importance", ascending=True)
            fig2 = px.bar(fi, x="importance", y="feature", orientation="h",
                          template="plotly_dark", title="Feature Importances")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")

    # Classification report
    with st.expander("📋 Full Classification Report"):
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).T.style.background_gradient(cmap="Greens"),
                     use_container_width=True)


# ── TAB 4 · PREDICT ───────────────────────────────────────────────────────────
with tab_predict:
    st.header("Live Prediction")

    if not st.session_state.trained:
        st.info("Train a model first (see the **Train** tab).")
        st.stop()

    clf          = st.session_state.model
    feature_cols = st.session_state.feature_cols
    df           = st.session_state.df
    X_ref        = df[feature_cols].select_dtypes(include="number")

    st.markdown("Adjust the sliders to set feature values, then click **Predict**.")

    # Dynamically build input widgets from feature stats
    inputs = {}
    cols = st.columns(min(3, len(X_ref.columns)))
    for i, col_name in enumerate(X_ref.columns):
        mn  = float(X_ref[col_name].min())
        mx  = float(X_ref[col_name].max())
        med = float(X_ref[col_name].median())
        with cols[i % len(cols)]:
            inputs[col_name] = st.slider(col_name, mn, mx, med)

    if st.button("🔮 Predict", type="primary"):
        sample = pd.DataFrame([inputs])
        pred      = clf.predict(sample)[0]
        pred_prob = clf.predict_proba(sample)[0]

        res_col, gauge_col = st.columns([1, 2])
        with res_col:
            st.success(f"**Prediction:** Class `{pred}`")
            for cls, prob in enumerate(pred_prob):
                st.write(f"Class {cls}: **{prob:.1%}**")
                st.progress(prob)

        with gauge_col:
            fig = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = float(pred_prob[1]) * 100,
                title = {"text": "Confidence (class 1) %"},
                gauge = {
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#1f77b4"},
                    "steps": [
                        {"range": [0, 40],  "color": "#d9534f"},
                        {"range": [40, 70], "color": "#f0ad4e"},
                        {"range": [70, 100],"color": "#5cb85c"},
                    ],
                },
            ))
            st.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# 6. FOOTER
# ──────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "🛠 **Streamlit ML UI Guide** · patterns: sidebar controls · tab workflow · "
    "session_state · cache_data / cache_resource · st.metric · st.form · st.spinner"
)
