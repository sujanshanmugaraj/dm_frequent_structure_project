"""
ModelMind Dashboard — Streamlit UI
"""
import streamlit as st
import json, os, sys, time
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="ModelMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1,h2,h3 { font-family: 'Space Mono', monospace !important; }

.main { background: #0a0e1a; }
[data-testid="stSidebar"] { background: #0d1220 !important; border-right: 1px solid #1e2d4a; }

.metric-card {
    background: linear-gradient(135deg, #0d1220 0%, #111827 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); border-color: #3b82f6; }
.metric-value { font-family: 'Space Mono', monospace; font-size: 2rem; color: #60a5fa; font-weight: 700; }
.metric-label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

.module-header {
    background: linear-gradient(90deg, #1e3a5f 0%, #0d1220 100%);
    border-left: 4px solid #3b82f6;
    padding: 12px 20px;
    border-radius: 0 8px 8px 0;
    margin: 20px 0 16px 0;
    font-family: 'Space Mono', monospace;
    color: #e2e8f0;
}

.tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px;
}
.tag-high   { background: #7f1d1d; color: #fca5a5; }
.tag-medium { background: #78350f; color: #fcd34d; }
.tag-low    { background: #14532d; color: #86efac; }
.tag-good   { background: #14532d; color: #86efac; }
.tag-bad    { background: #7f1d1d; color: #fca5a5; }

.rule-card {
    background: #0d1220;
    border: 1px solid #1e2d4a;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 0.85rem;
}
.pattern-chip {
    display: inline-block;
    background: #1e3a5f;
    color: #93c5fd;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    margin: 3px;
    font-family: 'Space Mono', monospace;
}

.stTabs [data-baseweb="tab-list"] { background: #0d1220; border-bottom: 1px solid #1e2d4a; }
.stTabs [data-baseweb="tab"]      { color: #94a3b8; font-family: 'Space Mono', monospace; font-size: 0.8rem; }
.stTabs [aria-selected="true"]    { color: #60a5fa !important; border-bottom: 2px solid #3b82f6; }
</style>
""", unsafe_allow_html=True)

# ── Load Pipeline Results ─────────────────────────────────────────────────────
@st.cache_data
def load_results():
    path = "output/modelmind/pipeline_results.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def run_pipeline_cached():
    with st.spinner("🔄 Running full pipeline (this may take a few minutes)..."):
        os.system("py -u modelmind_pipeline.py --force")
    st.cache_data.clear()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 ModelMind")
    st.markdown("<p style='color:#64748b;font-size:0.75rem;'>Intelligent Model Analysis Platform</p>", unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigation", [
        "🏠 Overview",
        "🔍 Module 1 — Pattern Discovery",
        "📊 Module 2 — Quality Scorer",
        "🚨 Module 3 — Anti-Pattern Detector",
        "💡 Module 4 — Recommendations",
        "📚 Module 5 — Pattern Library",
    ], label_visibility="collapsed")

    st.divider()
    if st.button("🔄 Re-run Pipeline", use_container_width=True):
        run_pipeline_cached()
        st.rerun()

    st.markdown("<p style='color:#475569;font-size:0.7rem;margin-top:20px;'>Built on: gSpan · Apriori · IsoForest · SMOTE · PrefixSpan · t-SNE · PCA · AgglomerativeClustering</p>", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
results = load_results()
if results is None:
    st.warning("⚠️ No results found. Running pipeline...")
    run_pipeline_cached()
    results = load_results()
    if results is None:
        st.error("Pipeline failed. Run `python main.py` manually.")
        st.stop()

m1 = results["module1"]
m2 = results["module2"]
m3 = results["module3"]
m4 = results["module4"]
m5 = results["module5"]
pm = results["pipeline_meta"]

metadata_df = pd.DataFrame(m1["metadata"])
features_df = pd.DataFrame(m1["features"])
enriched_df = pd.DataFrame(m5["enriched_metadata"])

COLORS = px.colors.qualitative.Set2

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown("# 🧠 ModelMind")
    st.markdown("<p style='color:#94a3b8;font-size:1.1rem;'>Intelligent Conceptual Model Analysis & Quality Platform</p>", unsafe_allow_html=True)
    st.markdown("---")

    # KPI row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (pm["n_models"],                  "Models Analyzed"),
        (pm["n_patterns"],                "Patterns Found"),
        (f"{m2['avg_quality_score']}/100","Avg Quality Score"),
        (m3["n_antipattern_models"],      "Anti-Pattern Models"),
        (len(m2["association_rules"]),    "Association Rules"),
        (len(m4["sequential_patterns"]), "Sequential Patterns"),
    ]
    for col, (val, label) in zip([c1,c2,c3,c4,c5,c6], kpis):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{val}</div>
            <div class='metric-label'>{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='module-header'>📌 Domain Distribution</div>", unsafe_allow_html=True)
        domain_counts = metadata_df["domain"].value_counts().reset_index()
        domain_counts.columns = ["domain", "count"]
        fig = px.bar(domain_counts, x="domain", y="count",
                     color="domain", color_discrete_sequence=COLORS,
                     template="plotly_dark")
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                          showlegend=False, height=280, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='module-header'>📌 Quality Distribution</div>", unsafe_allow_html=True)
        scores = [s["score"] for s in m2["quality_scores"]]
        fig = px.histogram(x=scores, nbins=12, template="plotly_dark",
                           color_discrete_sequence=["#3b82f6"])
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                          xaxis_title="Quality Score", yaxis_title="Count",
                          height=280, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Pipeline architecture diagram
    st.markdown("<div class='module-header'>🏗️ Pipeline Architecture</div>", unsafe_allow_html=True)
    modules = ["Module 1\nPattern Discovery\n(gSpan Mining)",
               "Module 2\nQuality Scorer\n(Apriori + IsoForest)",
               "Module 3\nAnti-Pattern\n(RF + SMOTE)",
               "Module 4\nRecommender\n(PrefixSpan + CF)",
               "Module 5\nPattern Library\n(Hierarchical + t-SNE)"]
    fig = go.Figure()
    for i, m in enumerate(modules):
        fig.add_trace(go.Scatter(
            x=[i], y=[0], mode="markers+text",
            marker=dict(size=60, color=COLORS[i], symbol="square"),
            text=[m], textposition="top center",
            textfont=dict(size=9, color="white")
        ))
        if i < len(modules)-1:
            fig.add_annotation(x=i+0.5, y=0, ax=0, ay=0,
                               xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowwidth=2,
                               arrowcolor="#3b82f6")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
        height=200, showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 1.2]),
        margin=dict(t=20, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODULE 1 — PATTERN DISCOVERY
# ══════════════════════════════════════════════════════════════════════════════
elif "Module 1" in page:
    st.markdown("# 🔍 Module 1 — Pattern Discovery Engine")
    st.markdown("<p style='color:#64748b;'>Frequent Subgraph Mining using gSpan algorithm</p>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Patterns Found",   pm["n_patterns"])
    col2.metric("Models Processed", pm["n_models"])
    col3.metric("Mining Time",      f"{m1['elapsed']}s")

    tabs = st.tabs(["📈 Pattern Stats", "🗺️ Model Space", "📋 Pattern Table"])

    with tabs[0]:
        st.markdown("<div class='module-header'>Top Patterns by Support</div>", unsafe_allow_html=True)
        if m1["patterns"]:
            pat_df = pd.DataFrame(m1["patterns"])
            fig = px.bar(pat_df.head(15), x="support", y="description",
                         orientation="h", color="support",
                         color_continuous_scale="Blues", template="plotly_dark")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                               yaxis={"categoryorder": "total ascending"},
                               height=400, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No patterns found. Try lowering min_support.")

    with tabs[1]:
        st.markdown("<div class='module-header'>Model Feature Space (PCA)</div>", unsafe_allow_html=True)
        if len(m5["pca_points"]) == len(enriched_df):
            fig = px.scatter(enriched_df,
                             x="pca_x", y="pca_y",
                             color="domain", symbol="quality",
                             hover_data=["model_id","n_nodes","n_edges"],
                             color_discrete_sequence=COLORS,
                             template="plotly_dark", size_max=12)
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                               height=420)
            pca_exp = m5["pca_explained"]
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"PC1 explains {round(pca_exp[0]*100,1)}% | PC2 explains {round(pca_exp[1]*100,1)}% of variance")

    with tabs[2]:
        st.markdown("<div class='module-header'>All Discovered Patterns</div>", unsafe_allow_html=True)
        if m1["patterns"]:
            df_show = pd.DataFrame(m1["patterns"])[["description","support","node_count"]]
            st.dataframe(df_show, use_container_width=True, height=400)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODULE 2 — QUALITY SCORER
# ══════════════════════════════════════════════════════════════════════════════
elif "Module 2" in page:
    st.markdown("# 📊 Module 2 — Model Quality Scorer")
    st.markdown("<p style='color:#64748b;'>Association Rule Mining (Apriori) + Anomaly Detection (Isolation Forest + LOF)</p>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Quality Score",   f"{m2['avg_quality_score']}/100")
    col2.metric("Association Rules",   len(m2["association_rules"]))
    col3.metric("Anomalies Detected",  m2["n_anomalies"])

    tabs = st.tabs(["📏 Quality Scores", "🔗 Association Rules", "🔴 Anomaly Detection"])

    with tabs[0]:
        st.markdown("<div class='module-header'>Per-Model Quality Scores</div>", unsafe_allow_html=True)
        qs_df = pd.DataFrame(m2["quality_scores"])
        qs_df["model_id"] = [m.get("model_id","") for m in m1["metadata"]]
        qs_df["domain"]   = [m.get("domain","")   for m in m1["metadata"]]
        qs_df["quality"]  = [m.get("quality","")  for m in m1["metadata"]]

        fig = px.scatter(qs_df, x="model_id", y="score", color="grade",
                         symbol="quality", hover_data=["domain"],
                         color_discrete_map={"A":"#22c55e","B":"#84cc16","C":"#eab308","D":"#ef4444"},
                         template="plotly_dark", size_max=12)
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                          height=380, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        grade_counts = qs_df["grade"].value_counts().reset_index()
        grade_counts.columns = ["grade","count"]
        fig2 = px.pie(grade_counts, values="count", names="grade",
                      color="grade",
                      color_discrete_map={"A":"#22c55e","B":"#84cc16","C":"#eab308","D":"#ef4444"},
                      template="plotly_dark", hole=0.4)
        fig2.update_layout(paper_bgcolor="#0a0e1a", height=300)
        st.plotly_chart(fig2, use_container_width=True)

    with tabs[1]:
        st.markdown("<div class='module-header'>Top Association Rules</div>", unsafe_allow_html=True)
        if m2["association_rules"]:
            rules = m2["association_rules"]
            for r in rules[:15]:
                ante = " + ".join(r["antecedent"])
                cons = " + ".join(r["consequent"])
                conf = r["confidence"]
                lift = r["lift"]
                color = "#22c55e" if lift > 1.2 else "#94a3b8"
                st.markdown(f"""
                <div class='rule-card'>
                    <span style='color:#60a5fa;font-family:Space Mono,monospace;'>{ante}</span>
                    <span style='color:#475569;'> ⟹ </span>
                    <span style='color:#f472b6;font-family:Space Mono,monospace;'>{cons}</span>
                    <span style='float:right;color:{color};'>conf={conf} · lift={lift}</span>
                </div>""", unsafe_allow_html=True)

            rule_df = pd.DataFrame(rules)
            if "support" in rule_df and "confidence" in rule_df:
                fig = px.scatter(rule_df.head(100),
                                 x="support", y="confidence", size="lift",
                                 color="lift", color_continuous_scale="Viridis",
                                 template="plotly_dark")
                fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220", height=350)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No rules found.")

    with tabs[2]:
        st.markdown("<div class='module-header'>Anomaly Detection Results</div>", unsafe_allow_html=True)
        anom_df = pd.DataFrame(m2["anomaly_results"])
        anom_df["model_id"] = [m.get("model_id","") for m in m1["metadata"]]
        anom_df["domain"]   = [m.get("domain","")   for m in m1["metadata"]]

        if "anomaly_score" in anom_df.columns:
            fig = px.bar(anom_df, x="model_id", y="anomaly_score",
                         color="is_anomaly",
                         color_discrete_map={True:"#ef4444", False:"#3b82f6"},
                         template="plotly_dark")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                               height=350, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

        anomalies = anom_df[anom_df.get("is_anomaly", pd.Series([False]*len(anom_df)))]
        if len(anomalies):
            st.markdown(f"**{len(anomalies)} anomalous models detected (both IsolationForest + LOF agree):**")
            st.dataframe(anomalies[["model_id","domain","anomaly_score"]],
                         use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODULE 3 — ANTI-PATTERN DETECTOR
# ══════════════════════════════════════════════════════════════════════════════
elif "Module 3" in page:
    st.markdown("# 🚨 Module 3 — Anti-Pattern Detector")
    st.markdown("<p style='color:#64748b;'>Classification (Decision Tree + Random Forest) + SMOTE for Imbalanced Learning</p>", unsafe_allow_html=True)

    tr = m3.get("training_results", {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Models with Anti-Patterns", m3["n_antipattern_models"])
    col2.metric("DT CV F1", tr.get("cv_results",{}).get("dt_cv_f1","N/A"))
    col3.metric("RF CV F1", tr.get("cv_results",{}).get("rf_cv_f1","N/A"))

    tabs = st.tabs(["🔴 Anti-Patterns", "🌳 Classifier", "📊 Risk Map"])

    with tabs[0]:
        st.markdown("<div class='module-header'>Anti-Pattern Definitions</div>", unsafe_allow_html=True)
        for name, info in m3["anti_pattern_definitions"].items():
            sev = info["severity"]
            tag_cls = f"tag-{sev.lower()}"
            st.markdown(f"""
            <div class='rule-card'>
                <strong style='color:#e2e8f0;font-family:Space Mono,monospace;'>{name}</strong>
                <span class='tag {tag_cls}'>{sev}</span><br>
                <span style='color:#94a3b8;'>{info['description']}</span>
            </div>""", unsafe_allow_html=True)

        # Rule-based results
        rb = m3["rule_based"]
        detected = [(i, r) for i, r in enumerate(rb) if r["has_anti_pattern"]]
        if detected:
            st.markdown("<div class='module-header'>Detected Anti-Patterns</div>", unsafe_allow_html=True)
            for i, r in detected:
                mid = m1["metadata"][i].get("model_id","")
                for ap in r["anti_patterns"]:
                    sev = ap["severity"]
                    st.markdown(f"""
                    <div class='rule-card'>
                        <span style='color:#60a5fa;'>{mid}</span> →
                        <span class='tag tag-{sev.lower()}'>{sev}</span>
                        <strong style='color:#f87171;'>{ap['pattern']}</strong>:
                        <span style='color:#94a3b8;'>{ap['description']}</span>
                    </div>""", unsafe_allow_html=True)

    with tabs[1]:
        st.markdown("<div class='module-header'>Feature Importance (Random Forest)</div>", unsafe_allow_html=True)
        fi = tr.get("feature_importance", {})
        if fi:
            fi_df = pd.DataFrame(list(fi.items()), columns=["feature","importance"])
            fig = px.bar(fi_df.sort_values("importance", ascending=True),
                         x="importance", y="feature", orientation="h",
                         color="importance", color_continuous_scale="Blues",
                         template="plotly_dark")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220", height=400)
            st.plotly_chart(fig, use_container_width=True)

        dt_rules = tr.get("dt_rules", "")
        if dt_rules:
            with st.expander("🌳 Decision Tree Rules"):
                st.code(dt_rules, language="text")

    with tabs[2]:
        st.markdown("<div class='module-header'>ML Risk Assessment Map</div>", unsafe_allow_html=True)
        ml_preds = m3["ml_predictions"]
        risk_df = pd.DataFrame(ml_preds)
        risk_df["model_id"] = [m.get("model_id","") for m in m1["metadata"]]
        risk_df["domain"]   = [m.get("domain","")   for m in m1["metadata"]]
        risk_df["n_nodes"]  = [m.get("n_nodes",0)   for m in m1["metadata"]]

        if "confidence" in risk_df.columns:
            fig = px.scatter(risk_df, x="model_id", y="confidence",
                             color="risk_level", size="n_nodes",
                             color_discrete_map={"HIGH":"#ef4444","MEDIUM":"#f59e0b","LOW":"#22c55e"},
                             template="plotly_dark", hover_data=["domain"])
            fig.add_hline(y=0.7, line_dash="dash", line_color="#ef4444",
                          annotation_text="High Risk Threshold")
            fig.add_hline(y=0.4, line_dash="dash", line_color="#f59e0b",
                          annotation_text="Medium Risk Threshold")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                               height=420, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODULE 4 — RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════
elif "Module 4" in page:
    st.markdown("# 💡 Module 4 — AI Recommendation Engine")
    st.markdown("<p style='color:#64748b;'>Sequential Pattern Mining (PrefixSpan) + Cosine Similarity + Collaborative Filtering</p>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    col1.metric("Sequential Patterns", len(m4["sequential_patterns"]))
    col2.metric("Models with Recs",    len(m4["recommendations"]))

    tabs = st.tabs(["⛓️ Sequential Patterns", "🎯 Recommendations", "🔎 Model Lookup"])

    with tabs[0]:
        st.markdown("<div class='module-header'>Sequential Pattern Insights</div>", unsafe_allow_html=True)
        for sp in m4["sequential_patterns"]:
            seq_str = " → ".join(sp["sequence"])
            st.markdown(f"""
            <div class='rule-card'>
                <span style='color:#a78bfa;font-family:Space Mono,monospace;'>{seq_str}</span>
                <span style='float:right;color:#60a5fa;'>support={sp['support']}</span><br>
                <span style='color:#94a3b8;font-size:0.82rem;'>{sp['insight']}</span>
            </div>""", unsafe_allow_html=True)

    with tabs[1]:
        st.markdown("<div class='module-header'>Top Recommendations per Domain</div>", unsafe_allow_html=True)
        recs = m4["recommendations"]
        rec_df = pd.DataFrame([{
            "model_id":       r["model_id"],
            "domain":         r["domain"],
            "quality_score":  r["quality_score"],
            "priority_action":r["priority_action"],
            "n_recs":         len(r["recommendations"])
        } for r in recs])

        fig = px.scatter(rec_df, x="domain", y="quality_score",
                         color="domain", size="n_recs",
                         hover_data=["model_id","priority_action"],
                         color_discrete_sequence=COLORS,
                         template="plotly_dark")
        fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        st.markdown("<div class='module-header'>Model-Level Recommendations</div>", unsafe_allow_html=True)
        model_ids = [r["model_id"] for r in m4["recommendations"]]
        selected = st.selectbox("Select Model", model_ids)
        rec = next((r for r in m4["recommendations"] if r["model_id"] == selected), None)
        if rec:
            st.markdown(f"**Domain:** `{rec['domain']}` | **Quality Score:** `{rec['quality_score']}/100`")
            st.markdown("**Similar Models:**")
            for sm in rec["similar_models"]:
                sim_pct = int(sm["similarity"]*100)
                q_cls = "tag-good" if sm["quality"]=="good" else "tag-bad"
                st.markdown(f"""
                <div class='rule-card'>
                    <span style='color:#60a5fa;'>{sm['model_id']}</span>
                    <span style='color:#94a3b8;'> ({sm['domain']})</span>
                    <span class='tag {q_cls}'>{sm['quality']}</span>
                    <span style='float:right;color:#a78bfa;'>{sim_pct}% similar</span>
                </div>""", unsafe_allow_html=True)
            st.markdown("**Recommendations:**")
            for r_item in rec["recommendations"]:
                pri = r_item.get("priority","MEDIUM")
                st.markdown(f"""
                <div class='rule-card'>
                    <span class='tag tag-{pri.lower()}'>{pri}</span>
                    <span class='pattern-chip'>{r_item['pattern']}</span><br>
                    <span style='color:#cbd5e1;'>{r_item['suggestion']}</span>
                </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODULE 5 — PATTERN LIBRARY
# ══════════════════════════════════════════════════════════════════════════════
elif "Module 5" in page:
    st.markdown("# 📚 Module 5 — Cross-Domain Pattern Library")
    st.markdown("<p style='color:#64748b;'>Hierarchical Clustering (AGNES) + PCA + t-SNE + Multi-level Mining</p>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Clusters Found",   len(set(m5["cluster_labels"])))
    col2.metric("Catalog Entries",  len(m5["pattern_catalog"]))
    col3.metric("PCA Variance",     f"{round(sum(m5['pca_explained'])*100,1)}%")

    tabs = st.tabs(["🗂️ Clusters", "🌐 t-SNE Map", "🔬 Multi-level Mining", "📖 Catalog"])

    with tabs[0]:
        st.markdown("<div class='module-header'>Hierarchical Cluster Analysis</div>", unsafe_allow_html=True)
        cs = m5["cluster_stats"]
        if cs:
            cl_rows = []
            for k, v in cs.items():
                cl_rows.append({"Cluster": int(k), "Name": v["name"],
                                 "Size": v["size"], "Cohesion": v["cohesion"]})
            cl_df = pd.DataFrame(cl_rows)
            fig = px.bar(cl_df, x="Name", y="Size", color="Cohesion",
                         color_continuous_scale="Teal", template="plotly_dark")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                               height=320, xaxis_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)

        # Model clusters scatter
        if "pca_x" in enriched_df.columns:
            enriched_df["cluster_name"] = enriched_df["cluster"].map(
                lambda c: cs.get(str(c),{}).get("name", f"Cluster {c}") if cs else f"Cluster {c}")
            fig2 = px.scatter(enriched_df, x="pca_x", y="pca_y",
                              color="cluster_name",
                              hover_data=["model_id","domain","quality"],
                              color_discrete_sequence=COLORS,
                              template="plotly_dark")
            fig2.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220", height=380)
            st.plotly_chart(fig2, use_container_width=True)

    with tabs[1]:
        st.markdown("<div class='module-header'>t-SNE Embedding — Model Space</div>", unsafe_allow_html=True)
        if "tsne_x" in enriched_df.columns and "tsne_y" in enriched_df.columns:
            fig = px.scatter(enriched_df, x="tsne_x", y="tsne_y",
                             color="domain", symbol="quality",
                             hover_data=["model_id","n_nodes","n_edges"],
                             color_discrete_sequence=COLORS,
                             template="plotly_dark")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220", height=480)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Each point = one model. Colors = domain. Shape = quality (good/bad)")

    with tabs[2]:
        st.markdown("<div class='module-header'>Multi-level Mining Analysis</div>", unsafe_allow_html=True)
        ml = m5["multilevel_mining"]
        for level, info in ml.items():
            st.markdown(f"**{level.upper()} Level** — features: {info['n_features']} | dominant: `{info['dominant_feature']}`")
            profile_df = pd.DataFrame([info["profile"]]).T.reset_index()
            profile_df.columns = ["Feature", "Mean Value"]
            fig = px.bar(profile_df, x="Feature", y="Mean Value",
                         color="Mean Value", color_continuous_scale="Blues",
                         template="plotly_dark")
            fig.update_layout(paper_bgcolor="#0a0e1a", plot_bgcolor="#0d1220",
                               height=240, showlegend=False, margin=dict(t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        st.markdown("<div class='module-header'>Searchable Pattern Catalog</div>", unsafe_allow_html=True)
        col_s, col_f = st.columns([3,1])
        search_q = col_s.text_input("🔍 Search patterns", placeholder="e.g. Class, Association")
        min_sup  = col_f.slider("Min Support", 1, 10, 2)

        catalog = m5["pattern_catalog"]
        filtered = [p for p in catalog
                    if (not search_q or search_q.lower() in p["description"].lower())
                    and p["support"] >= min_sup]

        for p in filtered[:20]:
            cl_name = cs.get(str(p["cluster"]),{}).get("name",f"Cluster {p['cluster']}") if cs else ""
            st.markdown(f"""
            <div class='rule-card'>
                <span style='color:#60a5fa;font-family:Space Mono,monospace;font-size:0.78rem;'>#{p['id']}</span>
                <span class='pattern-chip'>{cl_name}</span>
                <span style='float:right;color:#a78bfa;'>support={p['support']}</span><br>
                <span style='color:#cbd5e1;'>{p['description']}</span>
            </div>""", unsafe_allow_html=True)

        if not filtered:
            st.info("No patterns match your search.")
