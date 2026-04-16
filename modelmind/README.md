# 🧠 ModelMind — Intelligent Conceptual Model Analysis Platform

A full **Data Mining** project that analyzes software conceptual models (UML/Class Diagrams) using 10+ distinct data mining techniques across 5 integrated modules.

> Your existing gSpan pattern discovery project is **Module 1** — the foundation everything else builds on.

---

## 📐 Architecture

```
Raw Domain Models (JSON)
        ↓
┌─────────────────────────────────────────────────────────┐
│                    ModelMind Pipeline                   │
│                                                         │
│  Module 1 ── Pattern Discovery Engine                  │
│              gSpan Frequent Subgraph Mining             │
│              → feeds patterns to all other modules      │
│                          ↓                             │
│  Module 2 ── Model Quality Scorer                      │
│              Apriori Association Rule Mining            │
│              Isolation Forest + LOF Anomaly Detection   │
│                          ↓                             │
│  Module 3 ── Anti-Pattern Detector                     │
│              Decision Tree + Random Forest              │
│              SMOTE Imbalanced Learning                  │
│                          ↓                             │
│  Module 4 ── AI Recommendation Engine                  │
│              Sequential Pattern Mining (PrefixSpan)     │
│              Cosine Similarity Search                   │
│              Collaborative Filtering                    │
│                          ↓                             │
│  Module 5 ── Cross-Domain Pattern Library              │
│              Agglomerative Hierarchical Clustering      │
│              PCA + t-SNE Dimensionality Reduction       │
│              Multi-level Mining                         │
└─────────────────────────────────────────────────────────┘
        ↓
  Streamlit Dashboard (Interactive Visualizations)
```

---

## 🧪 Data Mining Concepts Covered

| Concept | Module | Algorithm |
|---|---|---|
| Frequent Pattern Mining | 1 | gSpan |
| Graph Mining | 1 | NetworkX DiGraph |
| Association Rule Mining | 2 | Apriori (mlxtend) |
| Anomaly Detection | 2 | Isolation Forest + LOF |
| Classification | 3 | Decision Tree + Random Forest |
| Imbalanced Learning | 3 | SMOTE (imbalanced-learn) |
| Sequential Pattern Mining | 4 | PrefixSpan-style |
| Similarity Search | 4 | Cosine Similarity |
| Collaborative Filtering | 4 | Item-based CF |
| Hierarchical Clustering | 5 | Agglomerative (AGNES) |
| Dimensionality Reduction | 5 | PCA + t-SNE |
| Multi-level Mining | 5 | Coarse/Medium/Fine |

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate sample data
```bash
python data/generate_data.py
```

### 3. Run the full pipeline
```bash
python main.py
# Force re-run (ignore cache):
python main.py --force
```

### 4. Launch the dashboard
```bash
streamlit run dashboard.py
```

---

## 📁 Project Structure

```
modelmind/
├── data/
│   ├── generate_data.py          # Synthetic domain model generator
│   └── *.json                    # Domain model files
├── modules/
│   ├── module1_pattern_discovery.py   # gSpan mining
│   ├── module2_quality_scorer.py      # Apriori + AnomalyDetection
│   ├── module3_antipattern_detector.py# RF + SMOTE
│   ├── module4_recommendation.py      # SeqMining + CF
│   └── module5_pattern_library.py     # Hierarchical + tSNE
├── output/                       # Generated results (JSON)
├── main.py                       # Pipeline orchestrator
├── dashboard.py                  # Streamlit UI
├── requirements.txt
└── README.md
```

---

## 📊 Expected Results

- **40 models** across 10 domains analyzed
- **15+ frequent patterns** discovered via gSpan
- **600+ association rules** mined (support ≥ 25%)
- **4 anomalous models** flagged by both IsoForest + LOF
- **4 structural clusters** via hierarchical clustering
- **86%+ variance** explained by first 2 PCA components
- Per-model quality scores (0–100) with A/B/C/D grades
- Tailored recommendations per domain using collaborative filtering

---

## 📚 Research Reference

Based on:
> Fumagalli et al. (2024). *Mining Frequent Structures in Conceptual Models*. arXiv:2406.07129v3

---

## 🛠️ Tech Stack

Python 3.9+ · NetworkX · scikit-learn · mlxtend · imbalanced-learn · Streamlit · Plotly · SciPy · Pandas · NumPy
