import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Titanic Dashboard", page_icon="🚢", layout="wide")

def show_chart(fig, container=st):
    """Render a plotly chart full-width on both old and new Streamlit versions."""
    try:
        container.plotly_chart(fig, width="stretch")
    except TypeError:
        container.plotly_chart(fig, use_container_width=True)


def show_table(data):
    try:
        st.dataframe(data, width="stretch")
    except TypeError:
        st.dataframe(data, use_container_width=True)


NUM_COLS = ["Age", "Fare", "FamilySize", "SibSp", "Parch", "FareLog"]
CAT_COLS = ["Pclass", "Sex", "Embarked", "Title", "Deck", "IsAlone", "HasCabin"]


# ---------------------------------------------------------------- data
@st.cache_data
def load_data(file):
    return pd.read_csv(file)


@st.cache_data
def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d["Embarked"] = d["Embarked"].fillna(d["Embarked"].mode()[0])
    d["HasCabin"] = d["Cabin"].notna().astype(int)
    d["Deck"] = d["Cabin"].str[0].fillna("U")
    d["Title"] = d["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    d["Title"] = d["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    rare = d["Title"].value_counts()[lambda s: s < 10].index
    d["Title"] = d["Title"].replace(rare, "Rare")
    d["Age"] = d["Age"].fillna(d.groupby("Title")["Age"].transform("median"))
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["FareLog"] = np.log1p(d["Fare"])
    d["Outcome"] = d["Survived"].map({0: "Died", 1: "Survived"})
    return d


@st.cache_resource
def train_model(d: pd.DataFrame):
    X, y = d[NUM_COLS + CAT_COLS], d["Survived"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
    ])
    model = Pipeline([("prep", prep), ("model", RandomForestClassifier(
        n_estimators=400, max_depth=8, random_state=42))])
    model.fit(X_tr, y_tr)
    return model, X_te, y_te


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🚢 Titanic Dashboard")
uploaded = st.sidebar.file_uploader("Upload Titanic-Dataset.csv", type="csv")
try:
    raw = load_data(uploaded if uploaded else "Titanic-Dataset.csv")
except FileNotFoundError:
    st.info("Upload **Titanic-Dataset.csv** in the sidebar (or place it next to app.py).")
    st.stop()

df = engineer(raw)

st.sidebar.subheader("Filters")
sex = st.sidebar.multiselect("Sex", df["Sex"].unique(), default=list(df["Sex"].unique()))
pclass = st.sidebar.multiselect("Class", sorted(df["Pclass"].unique()),
                                default=sorted(df["Pclass"].unique()))
port = st.sidebar.multiselect("Embarked", sorted(df["Embarked"].unique()),
                              default=sorted(df["Embarked"].unique()))
age_min, age_max = float(df["Age"].min()), float(df["Age"].max())
age_rng = st.sidebar.slider("Age", age_min, age_max, (age_min, age_max))

f = df[df["Sex"].isin(sex) & df["Pclass"].isin(pclass) & df["Embarked"].isin(port)
       & df["Age"].between(*age_rng)]

st.title("Titanic Survival Analysis")
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Explore", "🤖 Model", "🎯 Predict"])

# ---------------------------------------------------------------- overview
with tab1:
    if f.empty:
        st.warning("No passengers match the current filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Passengers", len(f))
        c2.metric("Survival rate", f"{f['Survived'].mean():.1%}")
        c3.metric("Average age", f"{f['Age'].mean():.1f}")
        c4.metric("Average fare", f"£{f['Fare'].mean():.2f}")

        a, b = st.columns(2)
        by_sex = f.groupby("Sex")["Survived"].mean().reset_index()
        show_chart(px.bar(by_sex, x="Sex", y="Survived", color="Sex",
                              title="Survival rate by sex", text_auto=".0%"), container=a)
        by_cls = f.groupby(["Pclass", "Sex"])["Survived"].mean().reset_index()
        show_chart(px.bar(by_cls, x="Pclass", y="Survived", color="Sex", barmode="group",
                              title="Survival rate by class and sex"), container=b)
        show_table(f.drop(columns=["Outcome"]).head(100))

# ---------------------------------------------------------------- explore
with tab2:
    if f.empty:
        st.warning("No passengers match the current filters.")
    else:
        a, b = st.columns(2)
        show_chart(px.histogram(f, x="Age", color="Outcome", nbins=30, barmode="overlay",
                                    opacity=0.7, title="Age distribution"), container=a)
        show_chart(px.box(f, x="Pclass", y="Fare", color="Outcome",
                              title="Fare by class and outcome"), container=b)
        a, b = st.columns(2)
        fam = f.groupby("FamilySize")["Survived"].mean().reset_index()
        show_chart(px.bar(fam, x="FamilySize", y="Survived",
                              title="Survival rate by family size"), container=a)
        ttl = f.groupby("Title")["Survived"].agg(["mean", "count"]).reset_index()
        show_chart(px.bar(ttl, x="Title", y="mean", hover_data=["count"],
                              title="Survival rate by title"), container=b)
        corr = f[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize"]].corr().round(2)
        show_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, title="Correlation matrix"),
)

# ---------------------------------------------------------------- model
model, X_te, y_te = train_model(df)
with tab3:
    pred = model.predict(X_te)
    prob = model.predict_proba(X_te)[:, 1]
    st.caption("Random Forest trained on 80% of the data; metrics below are on the 20% hold-out set.")
    m = st.columns(5)
    m[0].metric("Accuracy", f"{accuracy_score(y_te, pred):.3f}")
    m[1].metric("Precision", f"{precision_score(y_te, pred):.3f}")
    m[2].metric("Recall", f"{recall_score(y_te, pred):.3f}")
    m[3].metric("F1", f"{f1_score(y_te, pred):.3f}")
    m[4].metric("ROC-AUC", f"{roc_auc_score(y_te, prob):.3f}")

    a, b = st.columns(2)
    cm = confusion_matrix(y_te, pred)
    show_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                             x=["Died", "Survived"], y=["Died", "Survived"],
                             labels=dict(x="Predicted", y="Actual"), title="Confusion matrix"), container=a)
    fpr, tpr, _ = roc_curve(y_te, prob)
    roc = go.Figure()
    roc.add_scatter(x=fpr, y=tpr, name="Model")
    roc.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(dash="dash"))
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    show_chart(roc, container=b)

    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.named_steps["model"].feature_importances_, index=names)
    imp = imp.sort_values().tail(15).reset_index()
    imp.columns = ["Feature", "Importance"]
    show_chart(px.bar(imp, x="Importance", y="Feature", orientation="h",
                           title="Top 15 feature importances"))

# ---------------------------------------------------------------- predict
with tab4:
    st.subheader("Would this passenger have survived?")
    c1, c2, c3 = st.columns(3)
    p_sex = c1.selectbox("Sex", ["female", "male"])
    p_age = c1.number_input("Age", 0.5, 100.0, 28.0)
    p_cls = c2.selectbox("Class", [1, 2, 3])
    p_fare = c2.number_input("Fare", 0.0, 520.0, 32.0)
    p_port = c3.selectbox("Embarked", ["S", "C", "Q"])
    p_title = c3.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"])
    p_sib = c1.number_input("Siblings/Spouses aboard", 0, 8, 0)
    p_par = c2.number_input("Parents/Children aboard", 0, 6, 0)
    p_cab = c3.checkbox("Has a cabin")
    p_deck = c3.selectbox("Deck", list("ABCDEFGT") + ["U"], index=8) if p_cab else "U"

    fam = p_sib + p_par + 1
    row = pd.DataFrame([{
        "Age": p_age, "Fare": p_fare, "FamilySize": fam, "SibSp": p_sib, "Parch": p_par,
        "FareLog": np.log1p(p_fare), "Pclass": p_cls, "Sex": p_sex, "Embarked": p_port,
        "Title": p_title, "Deck": p_deck, "IsAlone": int(fam == 1), "HasCabin": int(p_cab),
    }])
    if st.button("Predict", type="primary"):
        p = model.predict_proba(row)[0, 1]
        st.progress(float(p))
        if p >= 0.5:
            st.success(f"Likely **survived** — probability {p:.1%}")
        else:
            st.error(f"Likely **did not survive** — survival probability {p:.1%}")
