import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from inference import get_classifier, MODEL_ORDER  # noqa: E402

st.set_page_config(page_title="Spade — Spam Detector", page_icon="📧", layout="wide")


@st.cache_resource
def load_classifier():
    return get_classifier()


def render_model_bar(name: str, info: dict):
    spam_pct = info["spam_probability"]
    color = "#d64545" if info["prediction"] == "Spam" else "#3a9d5c"
    st.markdown(
        f"""
        <div style="margin-bottom: 0.6rem;">
            <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:2px;">
                <span><b>{info['label']}</b></span>
                <span style="color:{color}; font-weight:600;">{info['prediction']} ({spam_pct}%)</span>
            </div>
            <div style="background:#e0e0e0; border-radius:4px; height:10px; width:100%;">
                <div style="background:{color}; width:{spam_pct}%; height:10px; border-radius:4px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.title("📧 Spade")
    st.caption(
        "A spam-detection ensemble combining Naive Bayes, Logistic Regression, "
        "Random Forest, K-Nearest Neighbors, and SVM, voting by majority."
    )

    try:
        clf = load_classifier()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info("Run `python models/train.py` from the project root, then restart this app.")
        return

    tab_classify, tab_metrics, tab_about = st.tabs(
        ["🔍 Classify", "📊 Model Performance", "ℹ️ About this data"]
    )

    with tab_classify:
        col_input, col_result = st.columns([1, 1], gap="large")

        with col_input:
            text = st.text_area(
                "Paste an email or message to classify",
                height=280,
                placeholder="Type or paste more than ~20 characters here...",
            )
            classify_clicked = st.button("Detect", type="primary", use_container_width=True)

        with col_result:
            if classify_clicked:
                if not text or len(text.strip()) < 5:
                    st.warning("Please enter at least a few words of text to classify.")
                else:
                    with st.spinner("Running through 5 models..."):
                        result = clf.classify(text)

                    verdict = result["ensemble_prediction"]
                    votes = result["spam_votes"]
                    total = result["total_models"]
                    agreement = result["agreement_pct"]

                    if verdict == "Spam":
                        st.error(f"### 🚨 {verdict}")
                    else:
                        st.success(f"### ✅ {verdict}")

                    st.caption(
                        f"Ensemble vote: **{votes}/{total} models** flagged this as spam "
                        f"({agreement}% agreement on the winning side)."
                    )

                    if agreement < 80:
                        st.warning(
                            "⚠️ The models disagreed meaningfully on this one. "
                            "Treat the verdict as a lean, not a certainty — see the "
                            "per-model breakdown below."
                        )

                    cov = result["diagnostics"]["vocabulary_coverage_pct"]
                    if cov < 50:
                        st.warning(
                            f"⚠️ Only {cov}% of the words in your text matched this "
                            f"model's known vocabulary ({result['diagnostics']['matched_vocabulary_tokens']}"
                            f"/{result['diagnostics']['total_tokens']} tokens). "
                            "Predictions on low-coverage text are less reliable — "
                            "the model is working with very little signal."
                        )

                    st.markdown("#### Per-model breakdown")
                    for name in MODEL_ORDER:
                        render_model_bar(name, result["per_model"][name])

                    with st.expander("Diagnostics"):
                        st.json(result["diagnostics"])
            else:
                st.info("Enter text and click **Detect** to see results here.")

    with tab_metrics:
        st.markdown("#### Held-out test set performance")
        st.caption(
            "Computed on a stratified 25% test split, never seen during training. "
            "Read this table critically: the ensemble does not win on every metric — "
            "SVM alone scores higher here. The ensemble's value is robustness to any "
            "single model's blind spots, not a guaranteed top score."
        )

        metrics = clf.metrics
        rows = []
        for name in MODEL_ORDER + ["ensemble"]:
            m = metrics[name]
            label = "Ensemble (majority vote)" if name == "ensemble" else clf.models[name].__class__.__name__
            rows.append({
                "Model": label,
                "Accuracy %": m["accuracy"],
                "Precision %": m["precision"],
                "Recall %": m["recall"],
                "F1 %": m["f1"],
            })

        st.dataframe(rows, use_container_width=True, hide_index=True)

        best_acc = max(metrics.items(), key=lambda kv: kv[1]["accuracy"])
        st.caption(f"Best accuracy this run: **{best_acc[0]}** at {best_acc[1]['accuracy']}%.")

    with tab_about:
        st.markdown(
            """
            **What this model actually learned from:** a pre-vectorized dataset of
            5,172 emails (≈29% spam, 71% legitimate), where each email is represented
            as counts of 3,000 vocabulary words rather than raw text. That matters for
            interpreting results: this app does not run the email you paste through
            stemming, lemmatization, or stopword removal — it counts how many of its
            words match the model's fixed 3,000-word vocabulary, then re-weights those
            counts via TF-IDF before feeding them to each classifier.

            **Why that's a meaningful caveat:** text using mostly words outside that
            vocabulary (different topic, different era, heavy jargon, non-English)
            will have low *vocabulary coverage* — shown in the diagnostics panel — and
            predictions on such text carry a wide margin of doubt the headline verdict
            won't show you on its own.

            **Source data composition:** the underlying vocabulary mixes legitimate
            energy-sector business correspondence (terms like *pipeline*, *mmbtu*,
            *nomination*) with injected promotional/pharmaceutical spam terms
            (*viagra*, *prescription*, *click here*). A classifier trained on this
            will be well-tuned to *this* spam style, and may generalize less cleanly
            to, say, modern phishing or social-engineering spam that uses different
            vocabulary entirely.
            """
        )


if __name__ == "__main__":
    main()
