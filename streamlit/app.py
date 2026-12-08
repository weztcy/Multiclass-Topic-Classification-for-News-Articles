"""Streamlit application for AG News Multiclass Topic Classification."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import datasets
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_SITE = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(PROJECT_ROOT), str(VENV_SITE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.modeling import explain_linear_prediction, predict_with_scores  # noqa: E402
from src.text_utils import preprocess_text  # noqa: E402


st.set_page_config(
    page_title="AG News Topic NLP | Multiclass Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

TOPIC_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

PRESET_EXAMPLES: dict[str, str] = {
    "World (UN Peacekeeping)": (
        "UN Peacekeeping Envoys Meet in Geneva to Broker Border Ceasefire Diplomats from twelve member states "
        "convened emergency talks on Thursday aimed at reopening humanitarian corridors and stabilizing regional "
        "border crossings."
    ),
    "Sports (Championship Final)": (
        "The national team won the championship after extra time. Substitute forward Elena Vance scored twice "
        "in the final fifteen minutes to seal a 3-2 victory at the packed stadium."
    ),
    "Business (Central Bank Rate)": (
        "Central Bank Holds Benchmark Interest Rate Amid Cooling Inflation Quarterly retail sales and "
        "manufacturing payrolls slowed slightly, prompting central bank governors to pause rate hikes while "
        "monitoring corporate bond yields."
    ),
    "Sci/Tech (AI Compiler)": (
        "Researchers Unveil Open-Weight Compiler That Cuts AI Inference Latency A university systems lab "
        "released a sparse matrix kernel library on Friday that reduces memory bandwidth usage by 42 percent "
        "on commodity server CPUs."
    ),
    "Dual-Topic (Sports + Business)": (
        "Premier Football Club Signs $450 Million Stadium Naming and Broadcast Deal The league champions "
        "announced a ten-year commercial partnership with a global telecommunications sponsor to finance "
        "stadium renovations and streaming rights."
    ),
    "Dual-Topic (Tech + Business)": (
        "Antitrust Regulators Fine Cloud Chipmaker Over Server Licensing Terms European competition authorities "
        "ordered the semiconductor giant to pay $1.2 billion and revise enterprise software contracts following "
        "a three-year investigation."
    ),
    "Dual-Topic (World + Tech)": (
        "Lawmakers Debate Cross-Border Cybersecurity Treaty for Submarine Fiber Cables Defense and "
        "communications ministers met in Brussels to draft shared incident-response protocols protecting "
        "undersea internet infrastructure."
    ),
    "Invalid Input (Whitespace-Only Test)": "   ",
}

DEFAULT_BATCH_JSONL = (
    '{"id": "sample-1", "text": "The national team won the championship after extra time."}\n'
    '{"id": "sample-2", "text": "European antitrust regulators fined the cloud chipmaker $1.2 billion over server licensing terms."}\n'
    '{"id": "sample-3", "text": "Quarterly manufacturing output rose 1.8 percent as export orders rebounded across Asia."}'
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading saved classification models...")
def load_models() -> dict[str, Any]:
    meta = _read_json(PROJECT_ROOT / "models" / "metadata.json")
    selected_pipe = joblib.load(PROJECT_ROOT / "models" / "selected_model.joblib")
    baseline_pipe = joblib.load(PROJECT_ROOT / "models" / "baseline.joblib")
    return {
        "meta": meta,
        "selected": selected_pipe,
        "baseline": baseline_pipe,
    }


@st.cache_data
def load_static_artifacts() -> dict[str, Any]:
    final = _read_json(PROJECT_ROOT / "metrics" / "final.json")
    audit = _read_json(PROJECT_ROOT / "data_audit.json")
    selection = _read_json(PROJECT_ROOT / "training" / "selection.json")
    eff_cfg = _read_json(PROJECT_ROOT / "effective_config.json")
    exp_path = PROJECT_ROOT / "training" / "experiments.csv"
    exp_df = pd.read_csv(exp_path) if exp_path.exists() else pd.DataFrame()
    return {
        "final": final,
        "audit": audit,
        "selection": selection,
        "eff_cfg": eff_cfg,
        "experiments": exp_df,
    }


@st.cache_data(show_spinner="Loading test evaluation records...")
def load_test_explorer_records() -> pd.DataFrame:
    eval_path = PROJECT_ROOT / "predictions" / "evaluation.jsonl"
    if not eval_path.exists():
        return pd.DataFrame()

    test_texts: list[str] = []
    ds_dir = PROJECT_ROOT / "dataset"
    if ds_dir.exists():
        ds = datasets.load_from_disk(str(ds_dir))
        if "test" in ds:
            test_texts = [str(row["text"]) for row in ds["test"]]

    rows: list[dict[str, Any]] = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if rec.get("model_role") != "selected":
                continue
            ex_id = str(rec.get("example_id", ""))
            cleaned = ""
            if ex_id.startswith("test:"):
                try:
                    idx = int(ex_id.split(":", 1)[1])
                    if 0 <= idx < len(test_texts):
                        cleaned = preprocess_text(test_texts[idx])
                except ValueError:
                    pass
            rows.append(
                {
                    "Example ID": ex_id,
                    "True": rec.get("target_label", ""),
                    "Predicted": rec.get("pred_label", ""),
                    "Correct": bool(rec.get("correct", False)),
                    "Words": int(rec.get("word_count", 0)),
                    "Cleaned Article Text": cleaned,
                }
            )
    return pd.DataFrame(rows)


def _predict_single(pipeline: Any, text: str, label_names: list[str], model_id: str, score_desc: str) -> dict[str, Any]:
    pred_ids, scores, score_type = predict_with_scores(pipeline, [text], label_names)
    pid = int(pred_ids[0])
    row_scores = scores[0]
    sorted_scores = sorted((float(v) for v in row_scores), reverse=True)
    margin_gap = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
    return {
        "label_id": pid,
        "label": label_names[pid],
        "model": model_id,
        "score_type": score_type,
        "score_meaning": score_desc,
        "margin_gap": round(float(margin_gap), 6),
        "scores": {label_names[k]: round(float(row_scores[k]), 6) for k in range(len(label_names))},
        "top_score": float(row_scores[pid]),
    }


def _plot_topic_scores(scores: dict[str, float], predicted_label: str, score_type: str):
    fig, ax = plt.subplots(figsize=(5.5, 3.0), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    topics = list(scores.keys())
    vals = [scores[t] for t in topics]
    colors = ["#3b82f6" if t == predicted_label else "#64748b" for t in topics]
    y_pos = np.arange(len(topics))

    bars = ax.barh(y_pos, vals, color=colors, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(topics, color="#cbd5e1", fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#475569", linewidth=1.0)
    ax.grid(axis="x", color="#1e293b", linestyle="-", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)

    min_v = min(vals)
    max_v = max(vals)
    pad = max((max_v - min_v) * 0.25, 0.35)
    if score_type == "class_probability":
        ax.set_xlim(0.0, 1.15)
        ax.set_xlabel("MultinomialNB Class Probability (sum = 1.0)", color="#94a3b8", fontsize=8.5)
    else:
        ax.set_xlim(min(min_v - pad, -0.5), max(max_v + pad, 0.5))
        ax.set_xlabel("LinearSVC Decision Margin (higher = stronger positive match)", color="#94a3b8", fontsize=8.5)

    for bar, v in zip(bars, vals):
        label_str = f"{v:+.4f}" if score_type != "class_probability" else f"{v:.4f}"
        if v >= 0:
            ax.text(v + pad * 0.06, bar.get_y() + bar.get_height() / 2, label_str,
                    va="center", ha="left", color="#f8fafc", fontsize=8.5, fontweight="bold")
        else:
            ax.text(v - pad * 0.06, bar.get_y() + bar.get_height() / 2, label_str,
                    va="center", ha="right", color="#f8fafc", fontsize=8.5, fontweight="bold")

    ax.tick_params(axis="x", colors="#94a3b8", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    fig.tight_layout()
    return fig


def _parse_batch_jsonl(raw_text: str) -> tuple[list[dict[str, Any]], str | None]:
    lines = raw_text.splitlines()
    if not lines or not raw_text.strip():
        return [], "Validation error: Batch JSONL input is empty (0 lines)."

    records: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            return [], f"Validation error: Line {idx}: empty line is not valid JSONL input; expected JSON object with non-empty 'text'."
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return [], f"Validation error: Line {idx}: invalid JSON syntax ({exc.msg})."
        if not isinstance(obj, dict):
            return [], f"Validation error: Line {idx}: expected a JSON object, got {type(obj).__name__}."
        if "text" not in obj:
            return [], f"Validation error: Line {idx}: missing required field 'text'."
        if not isinstance(obj["text"], str):
            return [], f"Validation error: Line {idx}: field 'text' must be a string, got {type(obj['text']).__name__}."
        if not obj["text"].strip():
            return [], f"Validation error: Line {idx}: field 'text' is empty or whitespace-only."
        records.append(obj)
    return records, None


def render_classifier_page(models: dict[str, Any]) -> None:
    st.title("Interactive News Topic Classifier")
    st.caption(
        "Classify English news headlines and article snippets into World, Sports, Business, or Sci/Tech "
        "using the exact preprocessing and locked pipeline saved by the training workflow."
    )

    meta = models["meta"]
    label_names = meta.get("label_names", TOPIC_NAMES)
    sel_info = meta.get("selected_model", {})
    base_info = meta.get("baseline_model", {})

    sel_label = f"Selected: {sel_info.get('experiment_id', 'linearsvc_word_1_2_char_wb_3_5_C1.0')}"
    base_label = f"Baseline: {base_info.get('experiment_id', 'baseline_mnb_word_1_2')}"

    col_m, col_info = st.columns([1.0, 2.2])
    choice = col_m.radio("Model Artifact", [sel_label, base_label])
    is_selected = choice == sel_label
    active_pipe = models["selected"] if is_selected else models["baseline"]
    active_info = sel_info if is_selected else base_info
    active_id = str(active_info.get("experiment_id", ""))
    score_type = str(active_info.get("score_type", "svm_decision_margin"))
    score_desc = str(active_info.get("score_description", ""))

    col_info.info(f"**Active Model:** `{active_id}`\n\n**Score Meaning (`{score_type}`):** {score_desc}")

    st.divider()
    st.subheader("Single Article Classification")

    if "article_text" not in st.session_state:
        st.session_state["article_text"] = PRESET_EXAMPLES["Sports (Championship Final)"]

    preset_choice = st.selectbox(
        "Load a preset example (including dual-topic & invalid whitespace test)",
        options=list(PRESET_EXAMPLES.keys()),
        index=1,
    )
    if st.button("Apply Preset to Input Box"):
        st.session_state["article_text"] = PRESET_EXAMPLES[preset_choice]

    article_text = st.text_area("News Article Text (English)", key="article_text", height=100)

    if not article_text or not article_text.strip():
        st.error("Validation error: Input field 'text' is empty or whitespace-only.")
    else:
        res = _predict_single(active_pipe, article_text, label_names, active_id, score_desc)
        cleaned_text = preprocess_text(article_text)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predicted Topic", res["label"])
        k2.metric("label_id", str(res["label_id"]))
        k3.metric("Top-1 Score", f"{res['top_score']:.4f}")
        k4.metric("Top-1 vs Top-2 Gap", f"{res['margin_gap']:.4f}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Per-Topic Score Breakdown**")
            fig = _plot_topic_scores(res["scores"], res["label"], res["score_type"])
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with c_right:
            st.markdown("**Top Contributing Features (Predicted Class)**")
            feats = explain_linear_prediction(active_pipe, article_text, res["label_id"], top_k=8)
            if feats:
                feat_df = pd.DataFrame(feats)
                feat_df["contribution"] = feat_df["contribution"].map(lambda v: f"{float(v):.4f}")
                feat_df["tfidf"] = feat_df["tfidf"].map(lambda v: f"{float(v):.4f}")
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

        with st.expander("Preprocessed Input & JSON Contract Output", expanded=True):
            st.markdown(f"**Preprocessed text:** `{cleaned_text}`")
            st.json(
                {
                    "label_id": res["label_id"],
                    "label": res["label"],
                    "model": res["model"],
                    "score_type": res["score_type"],
                    "margin_gap": res["margin_gap"],
                    "scores": res["scores"],
                }
            )

    st.divider()
    st.subheader("Batch JSONL Inference & Schema Validation")
    st.caption(
        'Paste JSONL lines (`{"text": "..."}`) or upload a `.jsonl` file. '
        "Invalid or empty lines report exact line numbers and causes."
    )

    uploaded = st.file_uploader("Upload JSONL file (optional)", type=["jsonl", "txt"])
    if "batch_jsonl_input" not in st.session_state:
        st.session_state["batch_jsonl_input"] = DEFAULT_BATCH_JSONL

    if uploaded is not None:
        raw_batch = uploaded.getvalue().decode("utf-8-sig")
    else:
        raw_batch = st.text_area("Batch JSONL Input", key="batch_jsonl_input", height=100)

    records, err = _parse_batch_jsonl(raw_batch)
    if err:
        st.error(err)
    elif records:
        texts = [r["text"] for r in records]
        pred_ids, scores, s_type = predict_with_scores(active_pipe, texts, label_names)
        table_rows: list[dict[str, Any]] = []
        jsonl_out_lines: list[str] = []
        for idx, (rec, text_val) in enumerate(zip(records, texts)):
            pid = int(pred_ids[idx])
            row_scores = scores[idx]
            sorted_s = sorted((float(v) for v in row_scores), reverse=True)
            gap = sorted_s[0] - sorted_s[1] if len(sorted_s) > 1 else sorted_s[0]
            rec_id = str(rec.get("id", f"row-{idx + 1}"))
            preview = text_val if len(text_val) <= 92 else text_val[:89] + "..."
            table_rows.append(
                {
                    "ID": rec_id,
                    "label_id": pid,
                    "Topic": label_names[pid],
                    "Margin Gap": round(gap, 4),
                    "Text Preview": preview,
                }
            )
            jsonl_out_lines.append(
                json.dumps(
                    {
                        "id": rec_id,
                        "text": text_val,
                        "label_id": pid,
                        "label": label_names[pid],
                        "model": active_id,
                        "score_type": s_type,
                        "margin_gap": round(gap, 6),
                        "scores": {label_names[k]: round(float(row_scores[k]), 6) for k in range(len(label_names))},
                    },
                    ensure_ascii=False,
                )
            )
        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True,
            hide_index=True,
            column_config={"Margin Gap": st.column_config.NumberColumn(format="%.4f")},
        )
        st.download_button(
            "Download Predictions JSONL",
            data="\n".join(jsonl_out_lines) + "\n",
            file_name="predictions.jsonl",
            mime="application/json",
        )


def render_evaluation_page(artifacts: dict[str, Any]) -> None:
    st.title("Model Training & Final Test Evaluation")

    final = artifacts["final"]
    selection = artifacts["selection"]
    eff_cfg = artifacts["eff_cfg"]
    exp_df = artifacts["experiments"]

    test_eval = final.get("test_evaluation", {})
    sel_eval = test_eval.get("selected", {}).get("overall", {})
    base_eval = test_eval.get("baseline", {}).get("overall", {})
    comp = test_eval.get("comparison", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Model", "LinearSVC", delta="C=1.0 | word+char")
    m2.metric(
        "Test Macro-F1 (Selected)",
        f"{float(sel_eval.get('macro_f1', 0.0)):.4f}",
        delta=f"{float(comp.get('macro_f1_delta', 0.0)):+.4f} vs baseline",
    )
    m3.metric(
        "Test Accuracy (Selected)",
        f"{float(sel_eval.get('accuracy', 0.0)):.4f}",
        delta=f"{float(comp.get('accuracy_delta', 0.0)):+.4f} vs baseline",
    )
    m4.metric("Official Test Size", f"{int(final.get('test_size', 7600)):,} rows")

    sel_exp = eff_cfg.get("selected_experiment", "linearsvc_word_1_2_char_wb_3_5_C1.0")
    val_n = final.get("validation_summary", {}).get("validation_size", 11982)
    rationale = selection.get("rationale", "")
    st.info(
        f"**Selected Experiment:** `{sel_exp}`\n\n"
        f"**Selection Rationale (Validation Split, N={val_n:,}):** {rationale}\n\n"
        f"**Seed & Environment:** `seed={eff_cfg.get('seed', 42)}`, "
        f"`Python {eff_cfg.get('python_version', '3.12.10')}`, "
        f"`Device {eff_cfg.get('device', 'CPU')}`, "
        f"`Split ID {eff_cfg.get('split_id', '')}`."
    )

    st.subheader("1. Validation Experiments Comparison (`experiments.csv`)")
    if not exp_df.empty:
        disp_exp = pd.DataFrame(
            {
                "Experiment": exp_df["experiment_id"],
                "Family": exp_df["model_family"],
                "Features": exp_df["feature_mode"],
                "Vocab": exp_df["vocab_size"],
                "Fit (s)": exp_df["fit_duration_sec"].map(lambda v: f"{float(v):.4f}"),
                "ms/1k": exp_df["infer_ms_per_1k"].map(lambda v: f"{float(v):,.4f}"),
                "Val F1": exp_df["val_macro_f1"].map(lambda v: f"{float(v):.4f}"),
                "Val Acc": exp_df["val_accuracy"].map(lambda v: f"{float(v):.4f}"),
                "Status": exp_df["status"],
            }
        )
        st.dataframe(disp_exp, use_container_width=True, hide_index=True)

    st.subheader("2. Per-Topic Final Test Performance (`split: test`)")
    sel_pc = sel_eval.get("per_class", {})
    base_pc = base_eval.get("per_class", {})
    topic_rows = []
    for topic in final.get("label_names", TOPIC_NAMES):
        s_t = sel_pc.get(topic, {})
        b_t = base_pc.get(topic, {})
        delta_f1 = float(s_t.get("f1", 0.0)) - float(b_t.get("f1", 0.0))
        topic_rows.append(
            {
                "Topic": topic,
                "Support": int(s_t.get("support", 1900)),
                "Base Prec": f"{float(b_t.get('precision', 0.0)):.4f}",
                "Base Rec": f"{float(b_t.get('recall', 0.0)):.4f}",
                "Base F1": f"{float(b_t.get('f1', 0.0)):.4f}",
                "Sel Prec": f"{float(s_t.get('precision', 0.0)):.4f}",
                "Sel Rec": f"{float(s_t.get('recall', 0.0)):.4f}",
                "Sel F1": f"{float(s_t.get('f1', 0.0)):.4f}",
                "F1 Delta": f"{delta_f1:+.4f}",
            }
        )
    st.dataframe(pd.DataFrame(topic_rows), use_container_width=True, hide_index=True)

    st.subheader("3. Performance by Article Word Length Bucket (Train-Defined Tertiles)")
    lbd = final.get("length_bucket_definition", {})
    cutoffs = lbd.get("tertile_cutoffs_words", {})
    st.caption(
        f"Boundaries computed on `train` (N={int(lbd.get('train_count', 107835)):,}): "
        f"p33.3 = {cutoffs.get('p33_3', 34)} words, p66.7 = {cutoffs.get('p66_7', 41)} words."
    )
    sel_lb = test_eval.get("selected", {}).get("length_buckets", {})
    base_lb = test_eval.get("baseline", {}).get("length_buckets", {})
    lb_rows = []
    for bucket in lbd.get("buckets", []):
        sb = sel_lb.get(bucket, {})
        bb = base_lb.get(bucket, {})
        df1 = float(sb.get("macro_f1", 0.0)) - float(bb.get("macro_f1", 0.0))
        lb_rows.append(
            {
                "Length Bucket": bucket,
                "Test Count": int(sb.get("count", 0)),
                "Baseline Macro-F1": f"{float(bb.get('macro_f1', 0.0)):.4f}",
                "Baseline Accuracy": f"{float(bb.get('accuracy', 0.0)):.4f}",
                "Selected Macro-F1": f"{float(sb.get('macro_f1', 0.0)):.4f}",
                "Selected Accuracy": f"{float(sb.get('accuracy', 0.0)):.4f}",
                "Macro-F1 Delta": f"{df1:+.4f}",
            }
        )
    st.dataframe(pd.DataFrame(lb_rows), use_container_width=True, hide_index=True)

    st.subheader("4. Final Test Figures")
    fc1, fc2 = st.columns(2)
    fig3 = PROJECT_ROOT / "figures" / "03_test_confusion_matrix.png"
    fig4 = PROJECT_ROOT / "figures" / "04_topic_f1_comparison.png"
    with fc1:
        if fig3.exists():
            st.image(str(fig3), caption="03_test_confusion_matrix.png", use_container_width=True)
    with fc2:
        if fig4.exists():
            st.image(str(fig4), caption="04_topic_f1_comparison.png", use_container_width=True)


def render_audit_page(artifacts: dict[str, Any]) -> None:
    st.title("Dataset Audit, Leakage Cleaning & Error Analysis")

    audit = artifacts["audit"]
    final = artifacts["final"]
    raw = audit.get("raw_splits", {})
    leak = audit.get("leakage_and_duplicates", {})
    fin_splits = audit.get("final_splits", {})

    raw_tr = int(raw.get("train", {}).get("num_rows", 120000))
    raw_te = int(raw.get("test", {}).get("num_rows", 7600))
    overlap = int(leak.get("train_test_overlap_train_row_count", 10))
    conflict = int(leak.get("train_conflicting_row_count", 44))
    dup = int(leak.get("train_duplicate_removed_count", 129))
    tr_n = int(fin_splits.get("train", {}).get("num_rows", 107835))
    va_n = int(fin_splits.get("validation", {}).get("num_rows", 11982))
    te_n = int(fin_splits.get("test", {}).get("num_rows", 7600))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Dataset Rows", f"{raw_tr + raw_te:,}", delta=f"Train {raw_tr:,} + Test {raw_te:,}")
    m2.metric("Train/Test Overlap Removed", f"{overlap}", delta=f"{overlap} normalized keys")
    m3.metric("Conflicting + Duplicate Removed", f"{conflict + dup}", delta=f"{conflict} conflict + {dup} dup")
    m4.metric("Final Clean Splits", f"{tr_n + va_n + te_n:,}", delta=f"Tr {tr_n:,} / Val {va_n:,} / Te {te_n:,}")

    st.subheader("1. Split & Class Support Distributions")
    fc1, fc2 = st.columns(2)
    fig1 = PROJECT_ROOT / "figures" / "01_topic_distribution.png"
    fig2 = PROJECT_ROOT / "figures" / "02_article_lengths.png"
    with fc1:
        if fig1.exists():
            st.image(str(fig1), caption="01_topic_distribution.png", use_container_width=True)
    with fc2:
        if fig2.exists():
            st.image(str(fig2), caption="02_article_lengths.png", use_container_width=True)

    st.subheader("2. Most Confused Topic Pairs on Test (`selected` model)")
    pairs = final.get("test_evaluation", {}).get("selected", {}).get("overall", {}).get("top_undirected_confused_pairs", [])
    if pairs:
        pair_rows = [
            {
                "Topic Pair": p["pair"],
                "Topic A": p["topic_a"],
                "Topic B": p["topic_b"],
                "A -> B": int(p["a_as_b"]),
                "B -> A": int(p["b_as_a"]),
                "Total Errors": int(p["total_confusions"]),
                "Combined Support": int(p["combined_support"]),
                "Confusion Rate": round(float(p["pair_confusion_rate"]), 4),
            }
            for p in pairs
        ]
        st.dataframe(
            pd.DataFrame(pair_rows),
            use_container_width=True,
            hide_index=True,
            column_config={"Confusion Rate": st.column_config.NumberColumn(format="%.4f")},
        )

    st.subheader("3. Interactive Test Error Explorer")
    explorer_df = load_test_explorer_records()
    if explorer_df.empty:
        st.warning("Test evaluation predictions file not found.")
        return

    f1, f2, f3 = st.columns(3)
    outcome = f1.selectbox("Outcome", ["Errors Only", "All Records", "Correct Only"])
    true_filter = f2.selectbox("True Topic", ["All"] + TOPIC_NAMES)
    pred_filter = f3.selectbox("Predicted Topic", ["All"] + TOPIC_NAMES)

    filtered = explorer_df
    if outcome == "Errors Only":
        filtered = filtered[~filtered["Correct"]]
    elif outcome == "Correct Only":
        filtered = filtered[filtered["Correct"]]
    if true_filter != "All":
        filtered = filtered[filtered["True"] == true_filter]
    if pred_filter != "All":
        filtered = filtered[filtered["Predicted"] == pred_filter]

    st.caption(f"Matching test records: {len(filtered):,} (showing first 8 examples)")
    disp = filtered.head(8)[["Example ID", "True", "Predicted", "Words", "Cleaned Article Text"]].reset_index(drop=True)
    st.table(disp.set_index("Example ID"))


def main() -> None:
    models = load_models()
    artifacts = load_static_artifacts()
    eff_cfg = artifacts["eff_cfg"]

    st.sidebar.title("AG News Topic NLP")
    st.sidebar.caption("Multiclass Classification Pipeline")
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "1. Interactive Classifier",
            "2. Model & Evaluation",
            "3. Dataset & Error Audit",
        ],
    )
    st.sidebar.divider()
    st.sidebar.markdown(f"**Selected Model:**\n`{eff_cfg.get('selected_experiment', 'linearsvc_word_1_2_char_wb_3_5_C1.0')}`")
    st.sidebar.markdown(f"**Baseline:** `{eff_cfg.get('baseline_experiment', 'baseline_mnb_word_1_2')}`")
    st.sidebar.markdown(f"**Seed:** `{eff_cfg.get('seed', 42)}`")
    st.sidebar.markdown(f"**Split ID:** `{eff_cfg.get('split_id', '671603f4da42f9c2')}`")

    if page == "1. Interactive Classifier":
        render_classifier_page(models)
    elif page == "2. Model & Evaluation":
        render_evaluation_page(artifacts)
    else:
        render_audit_page(artifacts)


if __name__ == "__main__":
    main()
