# TRI ARM NLP - Streamlit Application
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import torch
import plotly.graph_objects as go
import plotly.express as px
from arm_bert   import bert_classify, load_model
from arm_rag    import rag_classify, get_collection
from arm_rules  import rules_classify
from ensemble   import ensemble_classify
from preprocess import extract_negex_features

st.set_page_config(
    page_title="TRI ARM NLP — RAD-SAGE",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body,
[class*="css"],
.stApp,
.stApp > div,
.main,
.main > div,
.main .block-container,
section[data-testid="stMain"],
section[data-testid="stMain"] > div,
div[data-testid="stAppViewContainer"],
div[data-testid="stAppViewContainer"] > section {
    background-color: #ffffff !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #0f172a !important;
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

.main .block-container {
    padding-top: 2rem !important;
    max-width: 1280px !important;
    background: #ffffff !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important;
    border-bottom: 2px solid #e2e8f0 !important;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    color: #64748b !important;
    background: #ffffff !important;
}
.stTabs [aria-selected="true"] {
    color: #1d4ed8 !important;
    font-weight: 700 !important;
    background: #ffffff !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: #ffffff !important;
}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div > div {
    background-color: #ffffff !important;
    border-right: 1px solid #e2e8f0 !important;
}
section[data-testid="stSidebar"] * {
    color: #334155 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
}
section[data-testid="stSidebar"] h2 {
    color: #0f172a !important;
    font-size: 11px !important;
    font-weight: 700 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
}
section[data-testid="stSidebar"] strong { color: #0f172a !important; }
section[data-testid="stSidebar"] hr { border-color: #e2e8f0 !important; }

.stTextArea textarea {
    font-family: 'DM Mono', monospace !important;
    font-size: 14px !important;
    background: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 8px !important;
    color: #0f172a !important;
    line-height: 1.7 !important;
}
.stTextArea textarea:focus {
    border-color: #1d4ed8 !important;
    box-shadow: 0 0 0 3px rgba(29,78,216,0.10) !important;
}
.stTextArea label { color: #0f172a !important; }

.stButton > button {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
}
.stButton > button[kind="primary"] {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    border: none !important;
}
.stButton > button[kind="primary"]:hover { background: #1e40af !important; }
.stButton > button:not([kind="primary"]) {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1.5px solid #cbd5e1 !important;
}

.stSelectbox label, .stFileUploader label { color: #0f172a !important; font-size:15px !important; }
div[data-baseweb="select"] > div { background:#ffffff !important; border-color:#cbd5e1 !important; color:#0f172a !important; }

.stDataFrame { background:#ffffff !important; }
.stDataFrame * { color: #0f172a !important; font-family: 'DM Sans', sans-serif !important; }

.stWarning { background:#fffbeb !important; color:#92400e !important; border-color:#fcd34d !important; }
.stSpinner { color:#1d4ed8 !important; }
.stProgress > div > div { background:#1d4ed8 !important; }

/* Expander */
.streamlit-expanderHeader {
    background: #f8fafc !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #475569 !important;
}
.streamlit-expanderContent {
    background: #f8fafc !important;
    border: 1.5px solid #e2e8f0 !important;
    border-top: none !important;
    border-radius: 0 0 8px 8px !important;
}

/* Verdict boxes */
.verdict-CRITICAL  { background:#fff5f5; border:1px solid #fca5a5; border-left:4px solid #dc2626; padding:20px 24px; border-radius:8px; margin:12px 0; }
.verdict-PRIORITY  { background:#fffbeb; border:1px solid #fcd34d; border-left:4px solid #d97706; padding:20px 24px; border-radius:8px; margin:12px 0; }
.verdict-ROUTINE   { background:#f0fdf4; border:1px solid #86efac; border-left:4px solid #16a34a; padding:20px 24px; border-radius:8px; margin:12px 0; }
.verdict-UNCERTAIN { background:#faf5ff; border:1px solid #c4b5fd; border-left:4px solid #7c3aed; padding:20px 24px; border-radius:8px; margin:12px 0; }

.verdict-CRITICAL  .vt { color:#dc2626; font-size:28px; font-weight:700; margin-bottom:8px; }
.verdict-PRIORITY  .vt { color:#d97706; font-size:28px; font-weight:700; margin-bottom:8px; }
.verdict-ROUTINE   .vt { color:#16a34a; font-size:28px; font-weight:700; margin-bottom:8px; }
.verdict-UNCERTAIN .vt { color:#7c3aed; font-size:28px; font-weight:700; margin-bottom:8px; }
.verdict-meta { font-size:15px; color:#334155; line-height:1.9; }
.verdict-meta strong { color:#0f172a; }

.escalation-banner {
    background:#fef2f2; border:1.5px solid #dc2626;
    border-radius:8px; padding:14px 22px; margin:12px 0;
    font-size:15px; font-weight:700; color:#dc2626; text-align:center;
}
.ood-warning {
    background:#fffbeb; border:1.5px solid #d97706;
    border-radius:8px; padding:12px 18px; margin:8px 0;
    font-size:14px; color:#92400e;
}

/* Pipeline */
.pipeline-wrap { display:flex; gap:0; align-items:stretch; margin:16px 0; }
.layer-card {
    flex:1; background:#ffffff; border:1.5px solid #e2e8f0;
    border-radius:8px; padding:18px 14px;
}
.layer-card.active  { border-color:#1d4ed8; box-shadow:0 0 0 3px rgba(29,78,216,0.10); }
.layer-card.done-routine   { border-color:#86efac; background:#f0fdf4; }
.layer-card.done-critical  { border-color:#fca5a5; background:#fff5f5; }
.layer-card.done-priority  { border-color:#fcd34d; background:#fffbeb; }
.layer-card.done-uncertain { border-color:#c4b5fd; background:#faf5ff; }
.layer-card.done-none      { border-color:#e2e8f0; background:#f8fafc; }

.layer-num    { font-size:10px; font-weight:700; letter-spacing:0.12em; text-transform:uppercase; color:#94a3b8; margin-bottom:5px; }
.layer-name   { font-size:14px; font-weight:700; color:#0f172a; margin-bottom:4px; }
.layer-method { font-size:12px; color:#64748b; margin-bottom:12px; line-height:1.5; }
.layer-status { font-size:11px; font-weight:700; letter-spacing:0.07em; text-transform:uppercase; padding:3px 9px; border-radius:4px; display:inline-block; }
.layer-status.pending { background:#f1f5f9; color:#94a3b8; }
.layer-status.running { background:#eff6ff; color:#1d4ed8; }
.layer-status.done    { background:#f0fdf4; color:#16a34a; }
.layer-result { margin-top:10px; font-size:13px; font-weight:700; padding:5px 10px; border-radius:4px; display:inline-block; }
.layer-result.ROUTINE   { background:#dcfce7; color:#15803d; }
.layer-result.CRITICAL  { background:#fee2e2; color:#dc2626; }
.layer-result.PRIORITY  { background:#fef9c3; color:#ca8a04; }
.layer-result.UNCERTAIN { background:#ede9fe; color:#7c3aed; }
.layer-result.DONE      { background:#f1f5f9; color:#475569; }
.layer-arrow { display:flex; align-items:center; padding:0 6px; color:#cbd5e1; font-size:18px; flex-shrink:0; align-self:center; }

/* Arm cards */
.arm-card { background:#ffffff; border:1.5px solid #e2e8f0; border-radius:8px; padding:18px 20px; }
.arm-card-title { font-size:11px; font-weight:700; color:#64748b; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:10px; }
.arm-card-value { font-size:20px; font-weight:700; color:#0f172a; margin-bottom:5px; }
.arm-card-meta  { font-size:13px; color:#475569; }

/* Finding tags */
.finding-tag         { display:inline-block; background:#f1f5f9; border:1px solid #e2e8f0; border-radius:4px; padding:3px 10px; font-size:13px; color:#334155; margin:3px 4px; font-family:'DM Mono',monospace; }
.finding-tag.negated { background:#fff5f5; border-color:#fca5a5; color:#dc2626; }

/* Section label */
.section-label { font-size:11px; font-weight:700; color:#94a3b8; letter-spacing:0.12em; text-transform:uppercase; margin:24px 0 12px 0; padding-bottom:8px; border-bottom:1.5px solid #e2e8f0; }

/* Info block */
.info-block { background:#ffffff; border:1.5px solid #e2e8f0; border-radius:8px; padding:22px 26px; font-size:15px; color:#334155; line-height:1.9; }
.info-block strong { color:#0f172a; }
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    model, tokenizer = load_model()
    collection       = get_collection()
    return model, tokenizer, collection

# ── Gauge ─────────────────────────────────────────────────────────────────────
def render_gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        title={"text": title, "font": {"size": 13, "color": "#64748b", "family": "DM Sans"}},
        number={"suffix": "%", "font": {"size": 26, "color": "#0f172a", "family": "DM Sans"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#e2e8f0", "tickwidth": 1,
                     "tickfont": {"color": "#94a3b8", "family": "DM Sans"}},
            "bar":  {"color": color, "thickness": 0.7},
            "bgcolor": "#f8fafc",
            "bordercolor": "#e2e8f0",
            "borderwidth": 1,
            "steps": [
                {"range": [0,  40], "color": "rgba(220,38,38,0.07)"},
                {"range": [40, 70], "color": "rgba(217,119,6,0.07)"},
                {"range": [70,100], "color": "rgba(22,163,74,0.07)"},
            ],
        }
    ))
    fig.update_layout(
        height=200, margin=dict(t=40, b=0, l=20, r=20),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font_color="#334155", font_family="DM Sans"
    )
    return fig

# ── Arm votes ─────────────────────────────────────────────────────────────────
def render_votes(bert_u, rag_u, rules_u):
    color_map = {"CRITICAL":"#dc2626","PRIORITY":"#d97706","ROUTINE":"#16a34a","UNCERTAIN":"#7c3aed"}
    preds  = [bert_u, rag_u, rules_u]
    colors = [color_map.get(p, "#94a3b8") for p in preds]
    fig = go.Figure(go.Bar(
        x=["ClinicalBERT", "RAG + ChromaDB", "Rule-Based NegEx"],
        y=[1,1,1], text=preds, textposition="inside",
        marker_color=colors,
        textfont={"size":14, "color":"white", "family":"DM Sans"},
        marker_line_width=0,
    ))
    fig.update_layout(
        title={"text":"ARM PREDICTIONS", "font":{"size":11,"color":"#94a3b8","family":"DM Sans"}, "x":0},
        height=200, yaxis={"visible":False},
        xaxis={"tickfont":{"size":14,"color":"#334155","family":"DM Sans"}, "tickcolor":"#e2e8f0"},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        margin=dict(t=32, b=8, l=8, r=8),
    )
    return fig

# ── Live pipeline ─────────────────────────────────────────────────────────────
def result_color_class(label):
    return {"ROUTINE":"routine","CRITICAL":"critical","PRIORITY":"priority","UNCERTAIN":"uncertain"}.get(label,"none")

def render_pipeline_live(report_text, model, tokenizer, collection):
    arms_done = {}
    ph = st.empty()

    def draw(stage, results={}):
        stages = [
            {"num":"Layer 0","name":"NegEx Preprocessing","method":"Shared upstream invariant"},
            {"num":"Layer 1","name":"Rule-Based NegEx",   "method":"Deterministic symbolic logic"},
            {"num":"Layer 2","name":"RAG + ChromaDB",     "method":"Retrieval similarity"},
            {"num":"Layer 3","name":"ClinicalBERT",       "method":"Fine-tuned transformer"},
            {"num":"Layer 4","name":"Ensemble Voting",    "method":"Disagreement detector"},
        ]
        cards_html = ""
        for i, s in enumerate(stages):
            key = s["name"]
            if i < stage:
                res   = results.get(key)
                label = res if res else "DONE"
                css   = result_color_class(label)
                result_html = f'<div class="layer-result {label}">{label}</div>' if res else '<div class="layer-result DONE">Complete</div>'
                cards_html += f"""<div class="layer-card done-{css}">
                    <div class="layer-num">{s['num']}</div>
                    <div class="layer-name">{s['name']}</div>
                    <div class="layer-method">{s['method']}</div>
                    <div class="layer-status done">Complete</div>
                    {result_html}
                </div>"""
            elif i == stage:
                cards_html += f"""<div class="layer-card active">
                    <div class="layer-num">{s['num']}</div>
                    <div class="layer-name">{s['name']}</div>
                    <div class="layer-method">{s['method']}</div>
                    <div class="layer-status running">Running...</div>
                </div>"""
            else:
                cards_html += f"""<div class="layer-card">
                    <div class="layer-num">{s['num']}</div>
                    <div class="layer-name">{s['name']}</div>
                    <div class="layer-method">{s['method']}</div>
                    <div class="layer-status pending">Pending</div>
                </div>"""
            if i < len(stages) - 1:
                cards_html += '<div class="layer-arrow">&#8594;</div>'
        ph.markdown(f'<div class="pipeline-wrap">{cards_html}</div>', unsafe_allow_html=True)

    draw(0)
    time.sleep(0.4)
    arms_done["NegEx Preprocessing"] = None
    draw(1, arms_done)
    time.sleep(0.3)

    rules_result = rules_classify(report_text)
    arms_done["Rule-Based NegEx"] = rules_result["urgency_pred"]
    draw(2, arms_done)
    time.sleep(0.3)

    rag_result = rag_classify(report_text, collection)
    arms_done["RAG + ChromaDB"] = rag_result["urgency_pred"]
    draw(3, arms_done)
    time.sleep(0.3)

    bert_result = bert_classify(report_text, model, tokenizer)
    arms_done["ClinicalBERT"] = bert_result["urgency_pred"]
    draw(4, arms_done)
    time.sleep(0.3)

    final = ensemble_classify(report_text, model, tokenizer, collection)
    arms_done["Ensemble Voting"] = final["final_urgency"]
    draw(5, arms_done)

    return final

# ── Main ──────────────────────────────────────────────────────────────────────
def main():

    st.markdown("""
        <div style="margin-bottom:6px;display:flex;align-items:baseline;gap:16px;">
            <span style="font-size:26px;font-weight:700;color:#0f172a;letter-spacing:0.01em;">TRI ARM NLP</span>
            <span style="font-size:11px;color:#94a3b8;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;">RAD-SAGE</span>
        </div>
        <div style="font-size:15px;color:#475569;margin-bottom:22px;">
            Retrieval-Augmented Diagnostic Safety &amp; Grounded Ensemble for Radiology
        </div>
        <hr style="border:none;border-top:1.5px solid #e2e8f0;margin-bottom:22px;">
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## System")
        st.markdown(f"**Device:** {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}")
        st.markdown("---")
        st.markdown("## Classification Arms")
        st.markdown("**Arm I** — ClinicalBERT")
        st.markdown("**Arm II** — RAG + ChromaDB")
        st.markdown("**Arm III** — Rule-Based NegEx")
        st.markdown("---")
        st.markdown("## Safety Signal")
        st.markdown("Inter-arm disagreement triggers **UNCERTAIN** — mandatory human escalation.")
        st.markdown("---")
        st.markdown("## Dataset")
        st.markdown("Open-i Indiana — 3,955 reports")

    tab1, tab2, tab3 = st.tabs(["Classify Report", "Batch Evaluation", "System Architecture"])

    # ── Tab 1 ─────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-label">Radiology Report Input</div>', unsafe_allow_html=True)

        report_text = st.text_area(
            label="report",
            label_visibility="collapsed",
            height=170,
            placeholder="Paste radiology report findings and impression here...",
        )

        c1, c2, _ = st.columns([1.2, 1, 7])
        with c1:
            classify_btn = st.button("Classify", type="primary", use_container_width=True)
        with c2:
            clear_btn = st.button("Clear", use_container_width=True)

        if classify_btn:
            if not report_text.strip():
                st.warning("Please enter a radiology report before classifying.")
            else:
                model, tokenizer, collection = load_all()

                st.markdown('<div class="section-label">Processing Pipeline</div>', unsafe_allow_html=True)
                result = render_pipeline_live(report_text, model, tokenizer, collection)

                st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)

                if result["needs_escalation"]:
                    st.markdown(
                        '<div class="escalation-banner">ESCALATION REQUIRED — Human radiologist review needed</div>',
                        unsafe_allow_html=True
                    )

                if result["ood_warning"]:
                    st.markdown(
                        '<div class="ood-warning">Out-of-Distribution report — low similarity to training corpus. Exercise caution.</div>',
                        unsafe_allow_html=True
                    )

                u = result["final_urgency"]
                st.markdown(f"""
                    <div class="verdict-{u}">
                        <div class="vt">{u}</div>
                        <div class="verdict-meta">
                            Status: <strong>{result["urgency_status"]}</strong> &nbsp;&nbsp;
                            Urgency Confidence: <strong>{result["urgency_conf"]*100:.1f}%</strong><br>
                            Normality: <strong>{result["final_normality"]}</strong> &nbsp;&nbsp;
                            Normality Confidence: <strong>{result["normality_conf"]*100:.1f}%</strong>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                st.markdown("---")

                g1, g2, g3 = st.columns(3)
                with g1:
                    st.plotly_chart(render_gauge(result["urgency_conf"],          "Urgency Confidence",   "#1d4ed8"), use_container_width=True)
                with g2:
                    st.plotly_chart(render_gauge(result["normality_conf"],        "Normality Confidence", "#16a34a"), use_container_width=True)
                with g3:
                    st.plotly_chart(render_gauge(result.get("rag_similarity", 0), "RAG Similarity",       "#d97706"), use_container_width=True)

                st.plotly_chart(
                    render_votes(result["bert_urgency"], result["rag_urgency"], result["rules_urgency"]),
                    use_container_width=True
                )

                st.markdown('<div class="section-label">Individual Arm Predictions</div>', unsafe_allow_html=True)
                a1, a2, a3 = st.columns(3)
                with a1:
                    st.markdown(f"""<div class="arm-card">
                        <div class="arm-card-title">Arm I — ClinicalBERT</div>
                        <div class="arm-card-value">{result['bert_urgency']}</div>
                        <div class="arm-card-meta">Confidence: {result['bert_urgency_conf']*100:.1f}%</div>
                    </div>""", unsafe_allow_html=True)
                with a2:
                    st.markdown(f"""<div class="arm-card">
                        <div class="arm-card-title">Arm II — RAG + ChromaDB</div>
                        <div class="arm-card-value">{result['rag_urgency']}</div>
                        <div class="arm-card-meta">Similarity: {result['rag_similarity']:.3f}</div>
                    </div>""", unsafe_allow_html=True)
                with a3:
                    st.markdown(f"""<div class="arm-card">
                        <div class="arm-card-title">Arm III — Rule-Based NegEx</div>
                        <div class="arm-card-value">{result['rules_urgency']}</div>
                        <div class="arm-card-meta">Deterministic symbolic logic</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown('<div class="section-label">NegEx Clinical Findings</div>', unsafe_allow_html=True)
                n1, n2 = st.columns(2)
                with n1:
                    st.markdown("<div style='font-size:12px;font-weight:700;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px;'>Affirmed Findings</div>", unsafe_allow_html=True)
                    if result["affirmed_findings"]:
                        tags = "".join([f'<span class="finding-tag">{f}</span>' for f in set(result["affirmed_findings"])])
                        st.markdown(tags, unsafe_allow_html=True)
                    else:
                        st.markdown("<span style='font-size:14px;color:#94a3b8;'>None detected</span>", unsafe_allow_html=True)
                with n2:
                    st.markdown("<div style='font-size:12px;font-weight:700;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px;'>Negated Findings</div>", unsafe_allow_html=True)
                    if result["negated_findings"]:
                        tags = "".join([f'<span class="finding-tag negated">{f}</span>' for f in set(result["negated_findings"])])
                        st.markdown(tags, unsafe_allow_html=True)
                    else:
                        st.markdown("<span style='font-size:14px;color:#94a3b8;'>None detected</span>", unsafe_allow_html=True)

                # ── Raw JSON Output ───────────────────────────────────────────
                st.markdown('<div class="section-label" style="margin-top:20px;">Raw JSON Output</div>', unsafe_allow_html=True)
                with st.expander("View full ensemble response", expanded=False):
                    st.json({
                        "final_urgency":    result["final_urgency"],
                        "urgency_conf":     round(result["urgency_conf"], 4),
                        "urgency_status":   result["urgency_status"],
                        "final_normality":  result["final_normality"],
                        "normality_conf":   round(result["normality_conf"], 4),
                        "needs_escalation": result["needs_escalation"],
                        "ood_warning":      result["ood_warning"],
                        "arms": {
                            "bert": {
                                "urgency":    result["bert_urgency"],
                                "confidence": round(result["bert_urgency_conf"], 4),
                            },
                            "rag": {
                                "urgency":    result["rag_urgency"],
                                "similarity": round(result.get("rag_similarity", 0), 4),
                            },
                            "rules": {
                                "urgency": result["rules_urgency"],
                            },
                        },
                        "negex": {
                            "affirmed_findings": list(set(result["affirmed_findings"])),
                            "negated_findings":  list(set(result["negated_findings"])),
                        },
                    })

    # ── Tab 2 ─────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-label">Batch Report Evaluation</div>', unsafe_allow_html=True)
        st.markdown("<span style='font-size:14px;color:#475569;'>Upload a CSV with a <code>text</code>, <code>findings</code>, or <code>impression</code> column.</span>", unsafe_allow_html=True)
        st.markdown("")

        uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        if uploaded:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(), use_container_width=True)

            if st.button("Run Batch Classification", type="primary"):
                model, tokenizer, collection = load_all()
                if "combined_text" not in df.columns:
                    text_cols = [c for c in ["findings", "impression", "text"] if c in df.columns]
                    df["combined_text"] = df[text_cols].fillna("").agg(" ".join, axis=1) if text_cols else df.iloc[:, 0].astype(str)
                df["combined_text"] = df["combined_text"].fillna("").astype(str)

                results, bar = [], st.progress(0)
                for i, (_, row) in enumerate(df.iterrows()):
                    pred = ensemble_classify(row["combined_text"], model, tokenizer, collection)
                    results.append({
                        "Report":     row["combined_text"][:80] + "...",
                        "Urgency":    pred["final_urgency"],
                        "Normality":  pred["final_normality"],
                        "Confidence": f"{pred['urgency_conf']*100:.1f}%",
                        "Status":     pred["urgency_status"],
                        "Escalate":   "YES" if pred["needs_escalation"] else "No",
                    })
                    bar.progress((i + 1) / len(df))

                results_df = pd.DataFrame(results)
                st.dataframe(results_df, use_container_width=True)

                fig = px.pie(
                    results_df, names="Urgency", title="Urgency Distribution",
                    color="Urgency",
                    color_discrete_map={"CRITICAL":"#dc2626","PRIORITY":"#d97706","ROUTINE":"#16a34a","UNCERTAIN":"#7c3aed"}
                )
                fig.update_layout(
                    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                    font_color="#334155", title_font={"size":12,"color":"#94a3b8"},
                    font_family="DM Sans"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.download_button("Download Results CSV", results_df.to_csv(index=False), "triarm_results.csv", "text/csv")

    # ── Tab 3 ─────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-label">System Architecture</div>', unsafe_allow_html=True)

        arch_df = pd.DataFrame({
            "Arm":      ["I — ClinicalBERT", "II — RAG + ChromaDB", "III — Rule-Based NegEx", "Ensemble"],
            "Method":   ["Fine-tuned transformer (5 epochs)", "ChromaDB + all-MiniLM-L6-v2", "Pure Python NegEx", "Disagreement-weighted voting"],
            "Accuracy": ["99.62%", "93.30%", "30.85%", "98.19% (decided)"],
            "Role":     ["Primary neural signal", "Memory + OOD detection", "Symbolic baseline + NegEx safety", "Final clinical decision"],
        })
        st.dataframe(arch_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-label" style="margin-top:20px;">Design Principles</div>', unsafe_allow_html=True)
        st.markdown("""
            <div class="info-block">
                <strong>Novel Safety Signal</strong><br>
                Inter-arm disagreement is treated as a clinical safety signal, not a fallback.
                When all 3 arms disagree, the system outputs UNCERTAIN and mandates human escalation.<br><br>
                <strong>NegEx Invariant</strong><br>
                NegEx runs upstream of all three arms as a shared preprocessing step,
                ensuring "no pneumothorax" is never conflated with "pneumothorax" across the system.<br><br>
                <strong>OOD Detection</strong><br>
                RAG arm similarity score doubles as an out-of-distribution detector.
                Similarity &lt; 0.35 triggers automatic escalation regardless of other arm outputs.<br><br>
                <strong>Dataset</strong><br>
                Open-i Indiana Chest X-ray Collection — 3,955 radiology reports.
                Labels: ROUTINE / PRIORITY / CRITICAL urgency + NORMAL / ABNORMAL normality.
            </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-label" style="margin-top:24px;">Arm Accuracy</div>', unsafe_allow_html=True)
        perf = pd.DataFrame({
            "Arm":      ["Rule-Based NegEx", "RAG + ChromaDB", "ClinicalBERT", "Ensemble"],
            "Accuracy": [30.85, 93.30, 99.62, 98.19],
        })
        fig = px.bar(perf, x="Arm", y="Accuracy", text="Accuracy",
                     color="Accuracy", color_continuous_scale="Blues", range_y=[0, 115])
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside", textfont_color="#475569")
        fig.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            font_color="#334155", showlegend=False, font_family="DM Sans",
            xaxis={"tickcolor":"#e2e8f0","gridcolor":"#f1f5f9","tickfont":{"size":14,"color":"#334155"}},
            yaxis={"tickcolor":"#e2e8f0","gridcolor":"#f1f5f9","tickfont":{"color":"#334155"}},
            margin=dict(t=16, b=16),
        )
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main() 