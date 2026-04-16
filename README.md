# Frequent Structure Mining in Conceptual Models

## Overview
This project discovers recurring structural design patterns across diverse software conceptual models (UML/Class Diagrams). By representing domain models (like hospital management, banking apps, and e-commerce systems) as mathematical graphs, the project leverages **gSpan (Graph-Based Substructure Pattern Mining)** to automatically extract common architectural structures.

The end-to-end pipeline handles data validation, graph translation, frequent subgraph mining, algorithmic evaluation, unsupervised pattern clustering, and an interactive Streamlit UI for visualization.

---

## 🏗️ Architecture & Pipeline

The system is structured into a modular pipeline, managed by `main.py`:

```mermaid
graph TD
    A[JSON Domain Models] --> B[ConceptualModelLoader]
    B --> C[GraphBuilder]
    C --> D[GSpanExporter]
    D --> E[gSpan Text File]
    E --> F[GSpanRunner]
    F --> G[Raw Frequent Subgraphs]
    G --> H[GSpanPatternParser]
    H --> I[PatternClusterer]
    H --> J[Evaluator]
    I --> K[Streamlit Dashboard / Visualization]
    J --> K
```

### 1. Data Ingestion (`data_loader.py`)
Domain models are stored as `.json` files in the `data/` directory (e.g., `model_2_hospital.json`). Each JSON defines three core primitive lists: `classes`, `associations`, and `generalizations`. The `ConceptualModelLoader` validates the JSON schema ensuring integrity (e.g., no missing source/target IDs).

### 2. Graph Construction (`graph_builder.py`)
The `GraphBuilder` class utilizes `networkx` to translate the JSON models into Directed Graphs (`DiGraph`):
*   **Nodes**: Labelled as `Class`, `Association`, or `Generalization`.
*   **Edges**: Labelled as `source`, `target` (for associations) and `child`, `parent` (for inheritance).

### 3. Graph Export (`graph_exporter.py`)
The python data structures are converted into the standard transaction format required by gSpan (`t #`, `v <id> <label>`, `e <v1> <v2> <label>`) by the `GSpanExporter` and saved to `graphs_gspan.txt`.

### 4. Mining Engine (`gspan_runner.py`)
The `GSpanRunner` triggers the `gspan_mining` package via a system subprocess. It scans the graph database for all subgraphs that appear in a minimum number of domain models, controlled by the `min_support` threshold. 

### 5. Pattern Parsing (`pattern_parser.py`)
Because the raw gSpan output is purely numeric, `GSpanPatternParser` decodes the output back into human-readable structures (dictionaries containing arrays of nodes and edges with string labels) and ranks them by support frequency.

### 6. Pattern Clustering (`pattern_clusterer.py`)
To make sense of thousands of discovered patterns, `PatternClusterer` extracts an 8-dimensional feature vector for every subgraph:
*   Total Nodes & Edges
*   Counts of specific elements (Class nodes, Association nodes, Generalization nodes)
*   Graph Density
The patterns are then grouped into unsupervised categories using **KMeans clustering** (default K=4) via `scikit-learn`.

### 7. Evaluation & Reporting (`evaluation.py`, `report_exporter.py`)
The `Evaluator` iteratively tests different `min_support` parameters (e.g., 3, 4, 5, 6) measuring total pattern yield, "meaningful" pattern yield (filtered structures with >3 nodes), and algorithm runtime. The results are exported to localized CSVs.

### 8. Interactive Dashboard (`dashboard.py`, `visualizer.py`)
A comprehensive Streamlit environment (`dashboard.py`) visualises:
1.  **Mining Evaluation:** Trade-offs between threshold constraints and compute time.
2.  **Top Patterns:** Visual graphs (rendered via Graphviz/NetworkX) of the most ubiquitous software designs.
3.  **Clusters:** Breakdown of categorized pattern families (e.g., dense vs. sparse structures).
4.  **Upload & Mine Flow:** A feature allowing users to upload *new* models and test them against the canonical dataset.

---

## 🛠️ Setup & Execution

### Requirements
- Python 3.9+
- `pip install -r requirements.txt` (includes `networkx`, `scikit-learn`, `pandas`, `streamlit`, `gspan_mining`, `matplotlib`)

### 1. Running the Mining Pipeline
To run the full data validation, graph translation, mining, and evaluation pipeline from scratch:
```bash
python main.py
```
*(Note: To force a full re-mining of gSpan rather than using cached `.txt` output files, run `python main.py --force`)*

### 2. Launching the Dashboard
Once the output files inside the `output/` directory are generated, you can explore the data interactively:
```bash
streamlit run dashboard.py
```

---

## 📊 Expected Results

1.  **Pervasive Structural Overlap:** The platform commonly finds that completely disparate domains share exact architectural signatures. For instance, a 5-node pattern forming `Class -> Association -> Class -> Association -> Class` acts as a ubiquitous blueprint.
2.  **Threshold Sensitivity:** Setting `min_support = 3` yields thousands of granular patterns (taking ~15s), while strict support (`min_support = 6`) isolates less than 50 highly universal macro-patterns in ~1.2s.
3.  **Pattern Taxonomies:** The KMeans clusterer successfully categorizes small tight-knit inheritance trees separately from large chaining association graphs.
