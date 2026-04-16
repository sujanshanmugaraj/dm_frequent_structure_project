"""
main.py — Integrated pipeline for Graph-Based Frequent Pattern Mining
Aligned with the CM-Mining research paper (arXiv:2406.07129).

Pipeline phases:
  A. Load & validate models
  B. Build NetworkX graphs
  C. (optional) Filter node/edge label types   ← NEW (matches generateinput.py)
  D. Export to gSpan format
  E. Run gSpan mining
  F. Parse & rank patterns
  G. KMeans clustering                         ← existing
  H. Similarity-threshold clustering           ← NEW (matches graphClustering1.py)
  I. Known pattern matching                    ← NEW (matches kpatterns logic)
  J. Cluster quality evaluation                ← NEW (matches Experiment 3)
  K. UML-style visualisation                   ← NEW (matches back2UML + UMLviz)
  L. Support-range evaluation
  M. Export reports
"""

from src.data_loader          import ConceptualModelLoader
from src.graph_builder        import GraphBuilder
from src.graph_exporter       import GSpanExporter
from src.gspan_runner         import GSpanRunner
from src.pattern_parser       import GSpanPatternParser
from src.pattern_clusterer    import PatternClusterer
from src.similarity_clusterer import SimilarityClusterer
from src.known_pattern_matcher import KnownPatternMatcher
from src.cluster_evaluator    import ClusterEvaluator
from src.uml_renderer         import UMLRenderer
from src.visualizer           import PatternVisualizer
from src.evaluation           import Evaluator
from src.report_exporter      import ReportExporter

import os
import sys


# ──────────────────────────────────────────────────────────────────────────────
# CLI flags
# ──────────────────────────────────────────────────────────────────────────────
FORCE_REMINE      = "--force"      in sys.argv
ONLY_ASSOC        = "--only-assoc" in sys.argv   # mine only Class+Association
SKIP_GEN          = "--skip-gen"   in sys.argv   # exclude Generalization nodes
SIM_THRESHOLD     = 0.7                          # default similarity threshold
for arg in sys.argv:
    if arg.startswith("--sim="):
        try:
            SIM_THRESHOLD = float(arg.split("=")[1])
        except ValueError:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
USE_SCALED   = "--scaled" in sys.argv
DATA_DIR     = "data/scaled_dataset" if USE_SCALED else "data"
OUTPUT_DIR   = "output"
PATTERNS_DIR = os.path.join(OUTPUT_DIR, "patterns")
UML_DIR      = os.path.join(OUTPUT_DIR, "uml_patterns")

os.makedirs(OUTPUT_DIR,   exist_ok=True)
os.makedirs(PATTERNS_DIR, exist_ok=True)
os.makedirs(UML_DIR,      exist_ok=True)


def filter_meaningful_patterns(patterns, min_vertices=3, min_edges=2):
    return [p for p in patterns
            if len(p["vertices"]) >= min_vertices
            and len(p["edges"]) >= min_edges]


def main():
    print("\n" + "=" * 65)
    print("  Graph-Based Frequent Pattern Mining Pipeline")
    print("  arXiv:2406.07129 — CM-Mining implementation")
    print("=" * 65)

    # ── A. Load & validate ──────────────────────────────────────────
    loader = ConceptualModelLoader(DATA_DIR)
    models = loader.load_all_models()
    print(f"\nLoaded {len(models)} models.")
    loader.print_summary(models)

    validation_results = loader.validate_all_models(models)
    print("\nValidation Results")
    print("=" * 50)
    has_errors = False
    for model_id, errors in validation_results.items():
        if errors:
            has_errors = True
            print(f"\n  {model_id}")
            for err in errors:
                print(f"    - {err}")
    if has_errors:
        print("\nFix validation errors before continuing.")
        return
    print("All models are valid.")

    # ── B. Build graphs ─────────────────────────────────────────────
    builder = GraphBuilder()
    graphs  = builder.build_all_graphs(models)
    print(f"\nBuilt {len(graphs)} graphs.")
    if graphs:
        builder.print_graph_summary(graphs[0])

    # ── C. Configure label filtering ────────────────────────────────
    # Matches CM-Mining's filterClasses() / filterRelations() / filterEdges()
    include_node_types = None      # None = keep all
    include_edge_types = None

    if ONLY_ASSOC:
        include_node_types = ["Class", "Association"]
        include_edge_types = ["source", "target"]
        print("\n[Filter] Only-Association mode: Class + Association nodes, source + target edges")
    elif SKIP_GEN:
        include_node_types = ["Class", "Association"]
        include_edge_types = ["source", "target"]
        print("\n[Filter] Skip-Generalization mode: omitting Generalization nodes and child/parent edges")
    else:
        print("\n[Filter] Full graph mode: all node/edge types included")

    # ── D. Export to gSpan format ───────────────────────────────────
    exporter = GSpanExporter(
        include_node_types=include_node_types,
        include_edge_types=include_edge_types,
    )
    exporter.print_label_mappings()

    prefix = "scaled_" if USE_SCALED else ""
    gspan_input_file = os.path.join(OUTPUT_DIR, f"{prefix}graphs_gspan.txt")
    exporter.export_all_graphs(graphs, gspan_input_file)
    print(f"Graphs exported -> {gspan_input_file}")

    # ── E. gSpan mining ─────────────────────────────────────────────
    gspan_output_file = os.path.join(OUTPUT_DIR, f"{prefix}gspan_patterns.txt")
    if os.path.exists(gspan_output_file) and not FORCE_REMINE:
        print(f"\n[Cache] Reusing existing patterns file (--force to re-mine)")
        run_info = {"runtime_seconds": 0.0}
    else:
        calc_support = max(3, int(len(graphs) * 0.10))  # 10% support
        print(f"\n[Mining] Running gSpan with min_support={calc_support} (10% of {len(graphs)} graphs)")
        runner   = GSpanRunner(min_support=calc_support)
        run_info = runner.run_gspan(
            input_file=gspan_input_file,
            output_file=gspan_output_file,
            min_num_vertices=2,
            verbose=True,
        )
        print(f"Mining runtime: {run_info['runtime_seconds']:.4f}s")

    # ── F. Parse & rank ─────────────────────────────────────────────
    parser   = GSpanPatternParser()
    patterns = parser.parse_patterns(gspan_output_file)
    ranked   = parser.rank_patterns(patterns)
    print(f"\nTotal parsed patterns: {len(ranked)}")
    parser.print_pattern_summary(ranked, top_k=5)

    meaningful = filter_meaningful_patterns(ranked, min_vertices=3, min_edges=2)
    print(f"Meaningful patterns (≥3v, ≥2e): {len(meaningful)}")

    # ── G. KMeans clustering ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Phase G: KMeans Clustering")
    print("=" * 60)
    clusterer        = PatternClusterer(n_clusters=4, random_state=42)
    clustered        = clusterer.cluster(ranked)
    clusterer.print_cluster_summary(clustered)

    cluster_csv      = os.path.join(OUTPUT_DIR, "pattern_clusters.csv")
    cluster_sum_csv  = os.path.join(OUTPUT_DIR, "cluster_summary.csv")
    clusterer.export_cluster_csv(clustered, cluster_csv)
    clusterer.export_cluster_summary_csv(clustered, cluster_sum_csv)

    # ── H. Similarity-threshold clustering ───────────────────────────
    print("\n" + "=" * 60)
    print(f"Phase H: Similarity Clustering  (threshold={SIM_THRESHOLD})")
    print("=" * 60)
    sim_clusterer  = SimilarityClusterer(threshold=SIM_THRESHOLD)

    # Work on a capped subset so the O(N²) matrix stays fast
    TOP_N          = min(500, len(ranked))
    sim_patterns   = ranked[:TOP_N]
    sim_pats, sim_matrix = sim_clusterer.cluster(sim_patterns)
    sim_clusterer.print_summary(sim_pats)

    sim_matrix_csv = os.path.join(OUTPUT_DIR, "similarity_matrix.csv")
    sim_cluster_csv= os.path.join(OUTPUT_DIR, "sim_clusters.csv")
    sim_clusterer.export_matrix_csv(sim_pats, sim_matrix, sim_matrix_csv)
    sim_clusterer.export_cluster_csv(sim_pats, sim_cluster_csv)

    # Sync sim_cluster back to main ranked list
    sim_map = {p["pattern_id"]: p.get("sim_cluster") for p in sim_pats}
    for p in ranked:
        p["sim_cluster"] = sim_map.get(p["pattern_id"])

    # ── I. Known pattern matching ────────────────────────────────────
    print("\n" + "=" * 60)
    print("Phase I: Known Pattern Matching")
    print("=" * 60)
    matcher  = KnownPatternMatcher()
    ranked   = matcher.tag_patterns(ranked)
    matcher.print_summary(ranked)

    known_csv = os.path.join(OUTPUT_DIR, "known_patterns.csv")
    matcher.export_csv(ranked, known_csv)

    # ── J. Cluster quality evaluation ───────────────────────────────
    print("\n" + "=" * 60)
    print("Phase J: Cluster Quality Evaluation")
    print("=" * 60)
    evaluator_obj = ClusterEvaluator()
    quality_results = evaluator_obj.evaluate(
        clustered,
        cluster_key="cluster",
        output_file=os.path.join(OUTPUT_DIR, "cluster_quality.csv"),
    )
    evaluator_obj.print_summary(quality_results)

    if any(p.get("known_pattern") for p in clustered):
        evaluator_obj.export_confusion_matrix_csv(
            clustered,
            os.path.join(OUTPUT_DIR, "confusion_matrix.csv"),
        )

    # ── K. Visualisation ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Phase K: Visualisation")
    print("=" * 60)

    # Original graph — UML style
    uml_renderer = UMLRenderer(dpi=150)
    if graphs:
        model_img = os.path.join(OUTPUT_DIR, "sample_original_graph.png")
        uml_renderer.draw_model_graph(graphs[0], output_path=model_img)
        print(f"UML model graph saved → {model_img}")

    # Top patterns — UML style
    uml_renderer.render_top_k(meaningful, output_dir=UML_DIR, top_k=8)

    # Legacy spring-layout images (for backward compatibility with dashboard)
    legacy_vis = PatternVisualizer()
    legacy_vis.visualize_top_k_patterns(meaningful, output_dir=PATTERNS_DIR, top_k=5)
    print(f"Legacy pattern images saved → {PATTERNS_DIR}")

    # ── L. Support-range evaluation ──────────────────────────────────
    print("\n" + "=" * 60)
    print("Phase L: Support-Range Evaluation")
    print("=" * 60)
    support_evaluator   = Evaluator()
    support_values      = [3, 4, 5, 6]
    evaluation_results  = support_evaluator.evaluate_support_values(
        input_file=gspan_input_file,
        output_dir=OUTPUT_DIR,
        support_values=support_values,
        force_remine=FORCE_REMINE,
    )
    support_evaluator.print_results_table(evaluation_results)

    # ── M. Export reports ────────────────────────────────────────────
    report   = ReportExporter()
    eval_csv = os.path.join(OUTPUT_DIR, "evaluation_results.csv")
    top_csv  = os.path.join(OUTPUT_DIR, "top_patterns_summary.csv")
    report.save_evaluation_results(evaluation_results, eval_csv)
    report.save_pattern_summary(ranked, top_csv, top_k=10)
    print(f"\nEvaluation table      → {eval_csv}")
    print(f"Top patterns summary  → {top_csv}")

    print("\n" + "=" * 65)
    print("  Pipeline complete.")
    print(f"  Known    : {sum(1 for p in ranked if p.get('known_pattern','novel') != 'novel')}")
    print(f"  Novel    : {sum(1 for p in ranked if p.get('known_pattern','novel') == 'novel')}")
    if quality_results:
        sil = quality_results.get("silhouette_score", "—")
        dbi = quality_results.get("davies_bouldin_index", "—")
        print(f"  Silhouette Score      : {sil}")
        print(f"  Davies-Bouldin Index  : {dbi}")
    print("=" * 65)


if __name__ == "__main__":
    main()