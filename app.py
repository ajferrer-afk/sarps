"""SARPS - Student Academic Risk Prediction System (decision-support prototype)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import sarps_lib as S  # noqa: E402  (needed to unpickle the pipeline)

RED, MUTED, CHAR, GRAY, LIGHT = "#8C1D2C", "#C98B92", "#2B2B2B", "#8A8A8A", "#EDEDED"
NAMES = {"baseline": "Baseline RF", "fs_only": "Feature selection only", "tune_only": "Tuning only", "optimized": "Optimized RF"}

st.set_page_config(page_title="SARPS", page_icon=str(ROOT / "assets/bsu_logo.png"), layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', sans-serif; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
h1 { font-size: 1.65rem !important; font-weight: 600 !important; letter-spacing: -0.01em; color: #2B2B2B; padding-bottom: .1rem; }
h2, h3 { font-weight: 600 !important; color: #2B2B2B; letter-spacing: -0.005em; }
h3 { font-size: 1.02rem !important; margin-top: 1.4rem; }
[data-testid="stSidebar"] { background: #F5F5F5; border-right: 1px solid #E2E2E2; }
[data-testid="stSidebarNav"] a { border-radius: 3px; padding: .35rem .7rem; font-size: .92rem; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #FFFFFF; border-left: 3px solid #8C1D2C; font-weight: 600; }
[data-testid="stMetric"] { border-top: 2px solid #8C1D2C; padding-top: .55rem; }
[data-testid="stMetricLabel"] p { font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; color: #6B6B6B; }
[data-testid="stMetricValue"] { font-size: 1.7rem; font-weight: 600; }
.lead { color: #5A5A5A; font-size: .95rem; margin: -.2rem 0 1.2rem 0; max-width: 62rem; line-height: 1.55; }
.note { border-left: 3px solid #8C1D2C; background: #F7F7F7; padding: .7rem 1rem; font-size: .86rem; color: #444; margin: 1rem 0; line-height: 1.5; }
.result { border: 1px solid #DADADA; border-radius: 4px; padding: 1.1rem 1.3rem; background: #fff; }
.result.flag { border-left: 5px solid #8C1D2C; background: #FBF3F4; }
.result.ok { border-left: 5px solid #6B6B6B; background: #F7F7F7; }
.result .cat { font-size: 1.35rem; font-weight: 600; margin: .15rem 0 .2rem 0; }
.result .small { font-size: .84rem; color: #555; }
.sb-title { font-size: .8rem; color: #555; line-height: 1.45; padding: .4rem .2rem; border-top: 1px solid #DDD; margin-top: 1rem; }
div[data-testid="stForm"] { border: 1px solid #E2E2E2; border-radius: 4px; background: #FAFAFA; }
.stButton button, .stFormSubmitButton button { border-radius: 3px; font-weight: 500; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data / model
@st.cache_resource
def load_artifacts():
    meta = json.loads((ROOT / "model/metadata.json").read_text())
    res = json.loads((ROOT / "results/results_main.json").read_text())
    opt = joblib.load(ROOT / "model/sarps_optimized_rf.joblib")
    base = joblib.load(ROOT / "model/sarps_baseline_rf.joblib")
    return meta, res, opt, base


@st.cache_data
def load_records():
    meta, res, opt, base = load_artifacts()
    df = S.load_data(ROOT / "data/student-por.csv")
    df.insert(0, "Student ID", [f"S{i+1:04d}" for i in range(len(df))])  # synthetic identifiers
    feats = meta["features"]
    df["p_opt"] = opt.predict_proba(df[feats])[:, 1]
    df["pred_opt"] = (df.p_opt >= 0.5).astype(int)
    df["p_base"] = base.predict_proba(df[feats])[:, 1]
    df["pred_base"] = (df.p_base >= 0.5).astype(int)
    test = set(meta["test_index"])
    df["Partition"] = ["Held-out test" if i in test else "Training" for i in df.index]
    return df


meta, RES, OPT, BASE = load_artifacts()
DF = load_records()
FEATS = meta["features"]
SEL = sorted({S.encoded_to_original(f) for f in S.selected_encoded_features(OPT)}, key=lambda f: FEATS.index(f))


def style(fig, h=340, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=CHAR), showlegend=legend,
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)), bargap=0.35)
    fig.update_xaxes(showgrid=False, linecolor="#BBB", ticks="outside", tickcolor="#BBB")
    fig.update_yaxes(gridcolor="#ECECEC", zeroline=False)
    return fig


def header(title, lead):
    st.title(title)
    st.markdown(f'<div class="lead">{lead}</div>', unsafe_allow_html=True)


def disclaimer():
    st.markdown('<div class="note"><b>Decision-support only.</b> Predictions are statistical estimates learned from a '
                'historical dataset of Portuguese secondary-school students. They are not definitive judgments, do not '
                'establish causes, and must be reviewed by faculty or academic advisers before any intervention is considered.</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- pages
def page_overview():
    header("Overview", "Summary of the student records used to develop and evaluate the Random Forest risk model. "
           "A student is labelled <b>at risk</b> when the final grade (G3) is below the pass mark of 10 on the 0-20 scale.")
    test = DF[DF.Partition == "Held-out test"]
    flagged = int(test.pred_opt.sum())
    c = st.columns(4)
    c[0].metric("Student records", f"{len(DF):,}")
    c[1].metric("At risk (observed)", f"{int(DF.at_risk.sum())}", f"{DF.at_risk.mean()*100:.1f}% of records", delta_color="off")
    c[2].metric("Held-out test records", f"{len(test)}")
    c[3].metric("Flagged by model (test)", f"{flagged}", f"{flagged/len(test)*100:.1f}% of test records", delta_color="off")
    l, r = st.columns([1, 1.25])
    with l:
        st.markdown("### Academic risk distribution")
        n1 = int(DF.at_risk.sum()); n0 = len(DF) - n1
        fig = go.Figure(go.Bar(x=["Not at risk (G3 ≥ 10)", "At risk (G3 < 10)"], y=[n0, n1], marker_color=[GRAY, RED],
                               text=[f"{n0} ({n0/len(DF)*100:.1f}%)", f"{n1} ({n1/len(DF)*100:.1f}%)"], textposition="outside", width=0.5))
        fig.update_yaxes(title="Number of students", range=[0, n0 * 1.15])
        st.plotly_chart(style(fig, 330, False), use_container_width=True)
    with r:
        st.markdown("### Final grade distribution")
        cnt = DF.G3.value_counts().sort_index().reindex(range(0, 21), fill_value=0)
        fig = go.Figure(go.Bar(x=cnt.index, y=cnt.values, marker_color=[RED if g < 10 else GRAY for g in cnt.index]))
        fig.add_vline(x=9.5, line_dash="dash", line_color=CHAR, line_width=1, annotation_text="pass mark = 10", annotation_position="top left")
        fig.update_xaxes(title="Final grade G3 (0-20)", dtick=2); fig.update_yaxes(title="Number of students")
        st.plotly_chart(style(fig, 330, False), use_container_width=True)
    st.markdown("### Summary of model predictions on held-out test records")
    ct = pd.crosstab(test.at_risk.map({0: "Observed: not at risk", 1: "Observed: at risk"}),
                     test.pred_opt.map({0: "Predicted: not at risk", 1: "Predicted: at risk"}))
    a, b = st.columns([1, 1.25])
    a.dataframe(ct, use_container_width=True)
    tp = int(((test.pred_opt == 1) & (test.at_risk == 1)).sum()); fn = int(((test.pred_opt == 0) & (test.at_risk == 1)).sum())
    b.markdown(f"The optimized model identified **{tp} of {tp+fn}** students who were actually at risk in the held-out test "
               f"partition (recall {tp/(tp+fn):.2f}) and flagged {flagged} students for review in total. "
               "These records were not used for training, feature selection, or tuning.")
    st.markdown("### Academic indicators by observed outcome")
    g = DF.groupby(DF.at_risk.map({0: "Not at risk", 1: "At risk"}))[["G1", "G2", "absences", "failures", "studytime"]].mean().round(2)
    g.columns = ["Mean G1", "Mean G2", "Mean absences", "Mean past failures", "Mean study-time level"]
    st.dataframe(g, use_container_width=True)
    disclaimer()


def page_records():
    header("Student Records", "Anonymized records with synthetic identifiers (S0001-S0649). Model output is shown beside the observed outcome. "
           "Predictions for the <i>Training</i> partition are in-sample and therefore optimistic; use the <i>Held-out test</i> partition to judge model behaviour.")
    c = st.columns([1.1, 1.1, 1.1, 1.4])
    part = c[0].selectbox("Partition", ["All", "Held-out test", "Training"])
    outc = c[1].selectbox("Observed outcome", ["All", "At risk", "Not at risk"])
    pred = c[2].selectbox("Model prediction", ["All", "Flagged at risk", "Not flagged"])
    q = c[3].text_input("Student ID contains", placeholder="e.g. S0042")
    d = DF
    if part != "All": d = d[d.Partition == part]
    if outc != "All": d = d[d.at_risk == (outc == "At risk")]
    if pred != "All": d = d[d.pred_opt == (pred == "Flagged at risk")]
    if q: d = d[d["Student ID"].str.contains(q.strip(), case=False)]
    show = pd.DataFrame({"Student ID": d["Student ID"], "Partition": d.Partition, "School": d.school, "Age": d.age,
                         "Past failures": d.failures, "Absences": d.absences, "Study time": d.studytime, "G1": d.G1, "G2": d.G2,
                         "P(at risk)": d.p_opt.round(3), "Prediction": d.pred_opt.map({0: "Not at risk", 1: "At risk"}),
                         "Observed (G3)": d.at_risk.map({0: "Not at risk", 1: "At risk"}) + " (" + d.G3.astype(str) + ")"})
    st.caption(f"{len(show):,} of {len(DF):,} records shown")
    st.dataframe(show, use_container_width=True, hide_index=True, height=520,
                 column_config={"P(at risk)": st.column_config.ProgressColumn("P(at risk)", min_value=0, max_value=1, format="%.2f")})
    disclaimer()


def input_widget(f, key, default):
    lab = S.LABELS[f]
    if f in S.BINARY_CATS or f in S.NOMINAL_CATS:
        opts = S.BINARY_CATS.get(f) or S.NOMINAL_CATS[f]
        return st.selectbox(lab, opts, index=opts.index(default), key=key)
    lo, hi = meta["numeric_ranges"][f]
    return st.number_input(lab, min_value=lo, max_value=hi, value=int(default), step=1, key=key)


def page_predict():
    header("Risk Prediction", "Enter a student's academic indicators. The same preprocessing and trained Random Forest pipeline used in the experiments is applied to the input.")
    st.markdown(f"The optimized model retained **{len(SEL)} of {len(FEATS)}** indicators after feature selection: "
                + ", ".join(f"<b>{S.LABELS[f]}</b>" for f in SEL) + ".", unsafe_allow_html=True)
    defaults = meta["defaults"]
    with st.form("predict"):
        st.markdown("##### Indicators used by the optimized model")
        cols = st.columns(len(SEL))
        vals = {}
        for col, f in zip(cols, SEL):
            with col: vals[f] = input_widget(f, "in_" + f, defaults[f])
        with st.expander("Additional indicators (used only by the baseline model; defaults are training-set medians / modes)"):
            others = [f for f in FEATS if f not in SEL]
            cc = st.columns(4)
            for i, f in enumerate(others):
                with cc[i % 4]: vals[f] = input_widget(f, "in_" + f, defaults[f])
        go_ = st.form_submit_button("Run prediction", type="primary")
    row = pd.DataFrame([{f: vals.get(f, defaults[f]) for f in FEATS}])
    if not go_ and "ran" not in st.session_state:
        st.info("Set the indicators and select **Run prediction**.")
        return
    st.session_state["ran"] = True
    p = float(OPT.predict_proba(row)[0, 1]); pb = float(BASE.predict_proba(row)[0, 1])
    flag = p >= 0.5
    cls = "flag" if flag else "ok"
    cat = "Predicted: AT RISK — recommend academic review" if flag else "Predicted: NOT AT RISK"
    trees = OPT.named_steps["rf"].n_estimators
    st.markdown(f'<div class="result {cls}"><div class="small">OPTIMIZED RANDOM FOREST</div><div class="cat">{cat}</div>'
                f'<div class="small">Estimated probability of being at risk (final grade below 10): <b>{p*100:.1f}%</b> '
                f'(decision threshold 50%; average vote of {trees} trees).</div></div>', unsafe_allow_html=True)
    a, b = st.columns([1.2, 1])
    with a:
        st.markdown("### Prediction summary")
        ref = DF[DF.Partition == "Training"]
        rows = []
        for f in SEL:
            v = vals[f]
            if f in S.NUMERIC:
                r0 = ref[ref.at_risk == 0][f].median(); r1 = ref[ref.at_risk == 1][f].median()
                rows.append({"Indicator": S.LABELS[f], "Input": v, "Typical, not at risk": f"{r0:g}", "Typical, at risk": f"{r1:g}"})
            else:
                m0 = ref[ref.at_risk == 0][f].mode().iloc[0]; m1 = ref[ref.at_risk == 1][f].mode().iloc[0]
                rows.append({"Indicator": S.LABELS[f], "Input": v, "Typical, not at risk": f"{m0}", "Typical, at risk": f"{m1}"})
        st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, use_container_width=True)
        st.caption("Typical = training-set median (numeric) or most common value (School), by observed outcome.")
        st.markdown(f"The baseline model (all {len(FEATS)} indicators) gives an at-risk probability of **{pb*100:.1f}%** "
                    f"({'at risk' if pb >= 0.5 else 'not at risk'}) for the same input.")
    with b:
        fig = go.Figure(go.Bar(x=[p * 100], y=[""], orientation="h", marker_color=RED if flag else GRAY, width=0.35))
        fig.add_vline(x=50, line_dash="dash", line_color=CHAR, line_width=1, annotation_text="threshold 50%", annotation_position="top")
        fig.update_xaxes(range=[0, 100], title="Estimated probability of being at risk (%)"); fig.update_yaxes(visible=False)
        st.plotly_chart(style(fig, 170, False), use_container_width=True)
        st.caption("Held-out test performance of this model: recall "
                   f"{RES['test']['optimized']['recall']:.2f}, precision {RES['test']['optimized']['precision']:.2f}. "
                   "At this operating point roughly 4 in 10 flagged students were not actually at risk.")
    disclaimer()


def page_eval():
    header("Model Evaluation", "Baseline and optimized Random Forest compared under the same framework: a single stratified 80/20 split (test set used once) "
           "and nested cross-validation on the training partition.")
    T = RES["test"]; N = RES["nested_cv"]
    t1, t2, t3 = st.tabs(["Held-out test set", "Nested cross-validation", "Operating threshold"])
    with t1:
        mets = ["accuracy", "precision", "recall", "f1"]; lab = ["Accuracy", "Precision", "Recall", "F1-score"]
        tab = pd.DataFrame({NAMES[k]: [T[k][m] for m in mets] + [T[k]["roc_auc"], T[k]["n_features_used"]] for k in ["baseline", "optimized"]},
                           index=lab + ["ROC AUC", "Features used"])
        c1, c2 = st.columns([1, 1.4])
        c1.markdown("### Test metrics"); c1.dataframe(tab.style.format("{:.3f}", subset=pd.IndexSlice[lab + ["ROC AUC"], :]).format("{:.0f}", subset=pd.IndexSlice[["Features used"], :]), use_container_width=True)
        c1.caption(f"Test set: {RES['n_test']} records, {RES['n_at_risk_test']} at risk. Error bars show 95% bootstrap CIs and are wide because few at-risk students are in the test set.")
        fig = go.Figure()
        for k, col in [("baseline", GRAY), ("optimized", RED)]:
            v = [T[k][m] for m in mets]; ci = np.array([T[k]["ci95"][m] for m in mets]).T
            fig.add_bar(name=NAMES[k], x=lab, y=v, marker_color=col, text=[f"{x:.2f}" for x in v], textposition="inside", insidetextanchor="start",
                        error_y=dict(type="data", symmetric=False, array=ci[1] - np.array(v), arrayminus=np.array(v) - ci[0], color=CHAR, thickness=1, width=3))
        fig.update_layout(barmode="group", bargap=0.35); fig.update_yaxes(range=[0, 1.05], title="Score")
        c2.markdown("### Baseline vs optimized"); c2.plotly_chart(style(fig, 330), use_container_width=True)
        st.markdown("### Confusion matrices (positive class = at risk)")
        cc = st.columns(2)
        for col, k in zip(cc, ["baseline", "optimized"]):
            cm = np.array(T[k]["confusion_matrix"])
            fig = go.Figure(go.Heatmap(z=cm, x=["Not at risk", "At risk"], y=["Not at risk", "At risk"], text=cm, texttemplate="%{text}", textfont=dict(size=20),
                                       colorscale=[[0, "#FFFFFF"], [1, RED]], showscale=False, xgap=2, ygap=2))
            fig.update_xaxes(title="Predicted", side="bottom"); fig.update_yaxes(title="Actual", autorange="reversed")
            col.markdown(f"**{NAMES[k]}**   TN {cm[0,0]} · FP {cm[0,1]} · FN {cm[1,0]} · TP {cm[1,1]}")
            col.plotly_chart(style(fig, 280, False), use_container_width=True)
    with t2:
        order = ["baseline", "fs_only", "tune_only", "optimized"]
        rows = []
        for k in order:
            rows.append({"Configuration": NAMES[k], **{m.capitalize() if m != "f1" else "F1": f"{N[k]['mean'][m]:.3f} ± {N[k]['std'][m]:.3f}" for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}})
        st.markdown("### Mean ± SD over 10 outer folds (5-fold × 2 repeats, training partition)")
        st.dataframe(pd.DataFrame(rows).rename(columns={"Roc_auc": "ROC AUC"}), hide_index=True, use_container_width=True)
        fig = go.Figure()
        for m, nm, col in [("recall", "Recall", RED), ("precision", "Precision", GRAY), ("f1", "F1-score", MUTED)]:
            fig.add_bar(name=nm, x=[NAMES[k] for k in order], y=[N[k]["mean"][m] for k in order], marker_color=col,
                        error_y=dict(type="data", array=[N[k]["std"][m] for k in order], color=CHAR, thickness=1, width=3))
        fig.update_layout(barmode="group", bargap=0.3); fig.update_yaxes(range=[0, 1.05], title="Mean score")
        st.plotly_chart(style(fig, 340), use_container_width=True)
        W = RES["nested_tests"]["optimized"]
        st.markdown(f'<div class="note">Optimized vs baseline, paired over folds: recall {W["recall"]["mean_diff"]:+.3f} (Wilcoxon p = {W["recall"]["wilcoxon_p"]:.3f}), '
                    f'precision {W["precision"]["mean_diff"]:+.3f} (p = {W["precision"]["wilcoxon_p"]:.3f}), F1 {W["f1"]["mean_diff"]:+.3f} (p = {W["f1"]["wilcoxon_p"]:.3f}), '
                    f'ROC AUC {W["roc_auc"]["mean_diff"]:+.3f} (p = {W["roc_auc"]["wilcoxon_p"]:.3f}). Gains in recall come with a loss in precision; ranking quality (AUC) is essentially unchanged.</div>', unsafe_allow_html=True)
    with t3:
        st.markdown("### Precision and recall versus decision threshold")
        st.caption("Out-of-fold probabilities on the training partition (5-fold CV). The deployed system uses 0.50.")
        fig = go.Figure()
        for k, dash in [("baseline", "dot"), ("optimized", "solid")]:
            t = pd.DataFrame(RES["threshold_oof"][k])
            fig.add_scatter(x=t.threshold, y=t.recall, name=f"Recall – {NAMES[k]}", mode="lines+markers", line=dict(color=RED, dash=dash))
            fig.add_scatter(x=t.threshold, y=t.precision, name=f"Precision – {NAMES[k]}", mode="lines+markers", line=dict(color=GRAY, dash=dash))
        fig.update_xaxes(title="Decision threshold on P(at risk)"); fig.update_yaxes(title="Score", range=[0.3, 1.02])
        st.plotly_chart(style(fig, 360), use_container_width=True)
    disclaimer()


def page_features():
    header("Feature Analysis", "Which indicators the optimized model relies on. Importance describes <i>predictive</i> contribution within this dataset; it does not show that an indicator <i>causes</i> academic failure.")
    pi = RES["perm_importance"]["optimized"]; top = list(pi.items())[:6][::-1]
    l, r = st.columns(2)
    with l:
        st.markdown("### Permutation importance (held-out test, F1)")
        fig = go.Figure(go.Bar(y=[S.LABELS[k] for k, _ in top], x=[v["mean"] for _, v in top], orientation="h", marker_color=RED,
                               error_x=dict(type="data", array=[v["std"] for _, v in top], color=CHAR, thickness=1, width=3)))
        fig.update_xaxes(title="Mean drop in F1 when the indicator is shuffled"); fig.update_yaxes(showgrid=False)
        st.plotly_chart(style(fig, 380, False), use_container_width=True)
    with r:
        st.markdown("### Impurity-based importance (optimized RF)")
        md = list(RES["mdi_importance"].items())[::-1]
        fig = go.Figure(go.Bar(y=[S.LABELS[k] for k, _ in md], x=[v for _, v in md], orientation="h", marker_color=GRAY))
        fig.update_xaxes(title="Mean decrease in impurity (sums to 1)"); fig.update_yaxes(showgrid=False)
        st.plotly_chart(style(fig, 380, False), use_container_width=True)
    removed = [S.LABELS[f] for f in FEATS if f not in SEL]
    st.markdown("### Feature selection outcome")
    st.markdown(f"Retained ({len(SEL)}): " + ", ".join(S.LABELS[f] for f in SEL) + f". Removed ({len(removed)}): " + ", ".join(removed) + ".")
    st.markdown('<div class="note"><b>Interpretation caution.</b> The first- and second-period grades (G1, G2) dominate because they are earlier measurements of the same course performance that determines G3. '
                'High importance indicates predictive usefulness, not causal influence, and importance of correlated indicators can be shared or masked.</div>', unsafe_allow_html=True)
    disclaimer()


st.logo(str(ROOT / "assets/bsu_logo.png"), size="large")
nav = st.navigation([
    st.Page(page_overview, title="Overview", url_path="overview", default=True),
    st.Page(page_records, title="Student Records", url_path="records"),
    st.Page(page_predict, title="Risk Prediction", url_path="prediction"),
    st.Page(page_eval, title="Model Evaluation", url_path="evaluation"),
    st.Page(page_features, title="Feature Analysis", url_path="features"),
])
st.sidebar.markdown('<div class="sb-title"><b>SARPS</b><br>Student Academic Risk Prediction System<br>Batangas State University – The National Engineering University, Alangilan Campus<br>MSCS 213 – Computational Science</div>', unsafe_allow_html=True)
nav.run()
