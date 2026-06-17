```markdown
# Ensemble Spam Classification Pipeline

An optimized, five-model machine learning ensemble (Naive Bayes, Logistic Regression, Random Forest, K-Nearest Neighbors, Support Vector Machine) integrated with a diagnostic Streamlit interface. Spade is specifically engineered to execute robust binary classification on pre-vectorized, high-dimensional email datasets.

---

## 🚀 Deployment Protocol

Provision the isolated environment and execute the pipeline:

```bash
# 1. Resolve environmental dependencies
pip install -r requirements.txt

# 2. Execute the training pipeline and serialize model artifacts 
# Note: Execution takes ~40s; SVM calibration is the primary computational bottleneck.
python models/train.py          

# 3. Initialize the graphical diagnostic interface
streamlit run app/streamlit_app.py

```

---

## ⚙️ System Architecture & Data Topology

Unlike standard Natural Language Processing (NLP) pipelines that ingest raw linguistic corpora (necessitating preliminary tokenization, lemmatization, and stopword ablation), Spade is explicitly architected to interface with **pre-vectorized count matrices**.

The baseline dataset (`data/emails.csv`) constitutes a 5,172-row × 3,000-column sparse matrix. Each dimension represents a predefined vocabulary token, populated by term frequencies, terminating in a deterministic binary label (0 for Ham, 1 for Spam).

To accommodate this structural constraint without fabricating redundant lexical layers, the architecture applies a `TfidfTransformer` directly to the existing frequencies. This executes the mathematically rigorous derivation of Term Frequency-Inverse Document Frequency (TF-IDF) weights from a pre-computed count matrix, distinct from standard vectorizers that strictly expect raw string inputs.

During active inference, Spade utilizes a heuristic translation mechanism (`models/inference.py::text_to_counts`). It dynamically tokenizes arbitrary user input and calculates intersection counts against the serialized 3,000-word feature space, projecting novel text into the established geometric space prior to classification.

---

## 📊 Empirical Performance Analysis

*Note: Execution of `train.py` may introduce marginal metric divergence due to the stochastic initialization of the Random Forest and baseline environmental variances.*

| Model | Accuracy | Precision | Recall | F1 Score |
| --- | --- | --- | --- | --- |
| **Naive Bayes** | 86.8% | 94.7% | 57.6% | 71.6% |
| **Logistic Regression** | 94.0% | 90.5% | 88.8% | 89.6% |
| **Random Forest** | 95.4% | 92.9% | 90.9% | 91.9% |
| **K-Nearest Neighbors** | 87.9% | 72.8% | 92.8% | 81.6% |
| **Support Vector Machine** | **97.9%** | **95.3%** | **97.6%** | **96.4%** |
| **Ensemble (Majority Vote)** | 97.1% | 95.7% | 94.4% | 95.0% |

### Critical Evaluation of Ensemble Mechanics

Contrary to conventional assumptions regarding ensemble supremacy, **the standalone SVM empirically outpaces the majority-vote consensus across all primary metrics.** This phenomenon exposes a structural vulnerability in hard-voting mechanisms: they are susceptible to aggregate drag. When a constituent model significantly underperforms (e.g., Naive Bayes exhibiting a suboptimal 57.6% recall), it exerts undue gravitational pull on borderline classifications, overriding the superior decision boundary established by the SVM.

The strategic utility of this ensemble is therefore not raw accuracy optimization, but systemic **robustness**. It mitigates catastrophic failure against any single model's idiosyncratic blind spots. Furthermore, analyzing operational error vectors reveals that Naive Bayes, despite its weak recall, registers the lowest false-positive rate (12 instances). Conversely, KNN manifests severe operational friction with 130 false positives, making it a liability in production environments where legitimate traffic misclassification is severely penalized.

---

## ⚠️ Operational Constraints & Liabilities

1. **Heuristic Vocabulary Reconstruction:** The inference translation is inherently lossy. Because the exact lexical rules (e.g., specific stemming algorithms or case-folding parameters) of the origin dataset remain opaque, Spade relies on a best-effort mapping. To ensure absolute transparency, the UI surfaces a real-time `vocabulary_coverage_pct` diagnostic, quantifying the input's alignment with the model's recognized feature space.
2. **Distribution Shift Risk:** The serialized models map decision boundaries calibrated to a specific temporal domain (Enron-era corporate traffic mixed with rudimentary promotional spam). Deploying this model against modern, highly adversarial vectors (e.g., spear-phishing, polymorphic SMS payloads) introduces substantial risk of domain shift degradation.
3. **Static Model Weights:** The system relies on static artifact serialization (`.joblib`). It does not currently implement an online learning feedback loop for dynamic retraining from continuous user interactions.

---

## 📂 Repository Topology

```text
spam_classifier/
├── data/
│   └── emails.csv               # Baseline sparse matrix (must be supplied)
├── models/
│   ├── train.py                 # Pipeline instantiation and artifact generation
│   ├── inference.py             # Inference translation logic
│   └── artifacts/               # Serialized models (.joblib) and operational metrics
├── app/
│   └── streamlit_app.py         # Diagnostic graphical interface
└── requirements.txt             # Environment dependencies

```

```

```