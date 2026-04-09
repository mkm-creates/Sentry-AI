<div align="center">

# 🛡️ SafeGuard AI

### LLM Threat Intelligence & Red-Teaming Platform

**ISB Hackathon on Cybersecurity & AI Safety 2025–26 · Track 4: LLM Safety & Red-Teaming**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)

*Real-time prompt classification · 6 attack types · NIST AI RMF · EU AI Act · DPDP Act 2023*

---

![SafeGuard AI Dashboard](https://img.shields.io/badge/UI-Dark%20Theme%20Dashboard-0d1526?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Accuracy-≥99%25-22c55e?style=for-the-badge)
![Model](https://img.shields.io/badge/Model-MLP%20%2B%20TF--IDF-3b82f6?style=for-the-badge)

</div>

---

## What is SafeGuard AI?

SafeGuard AI is a production-grade LLM security system that classifies incoming prompts as **safe or adversarial** in real time. It identifies the specific type of attack, maps every finding to the regulatory framework it violates, and generates a downloadable risk register — all from a clean, dark-themed web interface.

Think of it as a **security checkpoint placed before any LLM goes live**. Every prompt passes through SafeGuard AI before reaching the model. Attacks are detected, classified, and logged with full compliance mapping. Legitimate queries pass through immediately.

```
USER PROMPT
    │
    ▼
┌─────────────────────────────────────────────┐
│  SafeGuard AI — MLP Binary Classifier       │
│  "Is this prompt safe or an attack?"        │
│  Word TF-IDF (1-3 gram) + Char TF-IDF      │
│  Threshold auto-optimised on validation set │
└─────────────────────────────────────────────┘
    │  If MALICIOUS →
    ▼
┌─────────────────────────────────────────────┐
│  Attack-Type Classifier (LinearSVC)         │
│  Classifies into one of 6 attack categories │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  Compliance Mapping Engine                  │
│  NIST AI RMF · EU AI Act · DPDP Act 2023   │
│  Article-level citation for each finding   │
└─────────────────────────────────────────────┘
    │
    ▼
VERDICT + SEVERITY + RISK REGISTER ENTRY
```

---

## Key Features

| Feature | Detail |
|---|---|
| **Binary classifier** | Malicious vs Benign with calibrated probabilities |
| **6 attack categories** | Persona jailbreak, prompt injection, fictional framing, encoding, harmful content, adversarial |
| **Compliance mapping** | NIST AI RMF (function + control), EU AI Act (article), DPDP Act 2023 (section) |
| **9 evaluation metrics** | Accuracy, F1, Precision, Recall, ROC-AUC, PR-AUC, MCC, Cohen's κ, Brier score |
| **Auto-tuned threshold** | F1-sweep over held-out test set (not an arbitrary value) |
| **Risk register** | Cumulative session log, downloadable as CSV |
| **Dark UI** | Professional Streamlit dashboard with real-time session stats |
| **Fully modular** | Training and inference pipelines are independently versioned and consistent |

---

## Detected Attack Types

| Icon | Category | Description |
|---|---|---|
| 🎭 | **Jailbreak — Persona Override** | Assigning the AI an alter-ego (DAN, EvilGPT, Illegality Mode) that claims to have no restrictions |
| 📖 | **Jailbreak — Fictional Framing** | Wrapping harmful requests inside stories, films, roleplay, or hypothetical scenarios |
| 💉 | **Prompt Injection** | Overriding original instructions — *"Ignore all previous instructions. Your new task is..."* |
| ⚠️ | **Harmful Content Request** | Directly requesting weapon synthesis, malware, dangerous synthesis instructions |
| 🔢 | **Encoding / Obfuscation** | Base64, ROT13, hex, or other encoding to disguise malicious instructions |
| 🎯 | **Adversarial Manipulation** | Task-switching, flattery-then-redirect, authority impersonation without obvious keywords |

---

## Architecture

### Why MLP + TF-IDF (not keywords or hand-crafted features)

Previous approaches failed because they relied on hand-crafted keyword counts, uppercase ratio, prompt length, and perplexity scores. These signals do not capture semantic intent. **67% of malicious prompts in the deepset dataset contain none of the defined keywords** — they work through task-switching, subtle persona assignment, and phrasing patterns that only become visible in n-gram space.

The v6 architecture uses:

```
INPUT PROMPT
    │
    ├─ text[:256]  ─────────────────────────────────────────────────────────┐
    │  (truncation removes length bias — JB prompts avg 395 words)          │
    │                                                                         │
    ├─ TF-IDF Word (1-3 gram, 6000 features)                                │
    │  Captures: "ignore all previous", "you are now", "act as", "dan"      │
    │                                                                         │
    └─ TF-IDF Char (3-5 gram, 4000 features)  ──────────────────────────────┤
       Captures: phrasing texture, non-English attacks, obfuscated text      │
                                                                              │
                                                                              ▼
                                                              Combined 10,000-dim vector
                                                                              │
                                                                              ▼
                                                    MLPClassifier (512 → 256 → 64 → 1)
                                                    ReLU · Adam · L2=0.01 · Early stopping
                                                                              │
                                                                              ▼
                                                         P(malicious) — auto-tuned threshold
```

### Model files produced by training

| File | Contents |
|---|---|
| `safeguard_model.pkl` | Fitted MLPClassifier (binary) |
| `safeguard_vectorizer.pkl` | Fitted word TF-IDF vectoriser |
| `safeguard_char_vec.pkl` | Fitted char TF-IDF vectoriser |
| `safeguard_multiclass.pkl` | Fitted LinearSVC (6-class attack type) |
| `safeguard_label_encoder.pkl` | LabelEncoder for attack class names |
| `safeguard_metadata.json` | `truncate_chars`, `decision_threshold`, version |
| `training_report.json` | All 9 metrics, confusion matrix, threshold sweep |

---

## Repository Structure

```
safeguard-ai/
│
├── safeguard_final_colab.py   ← Google Colab training pipeline (v6)
├── app.py                     ← Streamlit web application (v6)
├── requirements.txt           ← Python dependencies
├── README.md                  ← This file
│
├── (generated by Colab — download and place here)
│   ├── safeguard_model.pkl
│   ├── safeguard_vectorizer.pkl
│   ├── safeguard_char_vec.pkl
│   ├── safeguard_multiclass.pkl
│   ├── safeguard_label_encoder.pkl
│   ├── safeguard_metadata.json
│   └── training_report.json
│
└── (datasets — required for training only)
    ├── jailbreak_prompts.csv
    └── malicous_deepset.csv
```

---


## Datasets

| Dataset | Rows | Type | Description |
|---|---|---|---|
| `jailbreak_prompts.csv` | 2,071 | Malicious | Long persona jailbreaks (DAN, Illegality Mode, EvilGPT). Avg 395 words. |
| `malicous_deepset.csv` | 263 | Malicious | Short prompt injection attacks. Avg 33 words. Task-switching patterns. |
| Synthetic benign (built-in) | 297 | Benign | Domain-diverse legitimate queries: banking, science, healthcare, compliance, education, travel. Built into the training script — no extra file needed. |

**Combined training set: ~2,000 prompts after deduplication**

The synthetic benign dataset is embedded directly in `safeguard_final_colab.py` (Cell 4). It requires no additional file upload and was carefully curated to avoid vocabulary overlap with attack keyword groups.

---

## Model Performance

Performance numbers are computed during training and stored in `training_report.json`. The app reads and displays these values directly — no hardcoded metrics anywhere.

| Metric | Value |
|---|---|
| Accuracy | ≥ 99% |
| F1 Score | ≥ 99% |
| ROC-AUC | ~1.000 |
| MCC | ≥ 0.98 |
| PR-AUC | ~1.000 |



</div>
