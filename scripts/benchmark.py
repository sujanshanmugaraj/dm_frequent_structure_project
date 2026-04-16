"""
benchmark.py — Scalability benchmarking script
Matches Experiment 2 from the CM-Mining paper:
  "Run gSpan on 2, 4, 6, 8 models; measure per-phase timing."

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --support=4
"""

import sys
import os
import time
import csv

# allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader       import ConceptualModelLoader
from src.graph_builder     import GraphBuilder
from src.graph_exporter    import GSpanExporter
from src.gspan_runner      import GSpanRunner
from src.pattern_parser    import GSpanPatternParser
from src.pattern_clusterer import PatternClusterer

# ─── CLI args ────────────────────────────────────────────────────────────────
MIN_SUPPORT = 4
for arg in sys.argv:
    if arg.startswith("--support="):
        try:
            MIN_SUPPORT = int(arg.split("=")[1])
        except ValueError:
            pass

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
BENCH_CSV  = os.path.join(OUTPUT_DIR, "benchmark_results.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def benchmark_n_models(models, n: int, support: int) -> dict:
    """Run the full pipeline on the first n models and return per-phase timings."""
    subset = models[:n]
    result = {"n_models": n, "support": support}

    # Phase 1: Build graphs
    t0 = time.perf_counter()
    builder = GraphBuilder()
    graphs  = builder.build_all_graphs(subset)
    result["t_build_graphs"] = round(time.perf_counter() - t0, 4)

    # Phase 2: Export to gSpan format (temp file)
    import tempfile
    t0 = time.perf_counter()
    exporter   = GSpanExporter()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                      delete=False, encoding="utf-8") as tf:
        input_path = tf.name
    exporter.export_all_graphs(graphs, input_path)
    result["t_export"] = round(time.perf_counter() - t0, 4)

    # Phase 3: Mine (gSpan)
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                      delete=False, encoding="utf-8") as tf:
        output_path = tf.name
    runner   = GSpanRunner(min_support=support)
    run_info = runner.run_gspan(
        input_file=input_path,
        output_file=output_path,
        min_num_vertices=2,
        verbose=False,
    )
    result["t_mining"] = round(time.perf_counter() - t0, 4)

    # Phase 4: Parse
    t0 = time.perf_counter()
    parser   = GSpanPatternParser()
    patterns = parser.parse_patterns(output_path)
    ranked   = parser.rank_patterns(patterns)
    result["t_parse"]   = round(time.perf_counter() - t0, 4)
    result["n_patterns"]= len(ranked)

    # Phase 5: Cluster
    t0 = time.perf_counter()
    if len(ranked) >= 2:
        clusterer = PatternClusterer(n_clusters=min(4, len(ranked)), random_state=42)
        clusterer.cluster(ranked)
    result["t_cluster"] = round(time.perf_counter() - t0, 4)

    # Total
    result["t_total"] = round(
        result["t_build_graphs"] + result["t_export"] +
        result["t_mining"]       + result["t_parse"]  + result["t_cluster"],
        4
    )

    # Cleanup temp files
    for path in [input_path, output_path]:
        try:
            os.unlink(path)
        except Exception:
            pass

    return result


def main():
    print(f"\n{'='*60}")
    print(f"  Scalability Benchmark  (min_support={MIN_SUPPORT})")
    print(f"  Matches CM-Mining Experiment 2")
    print(f"{'='*60}\n")

    loader = ConceptualModelLoader(DATA_DIR)
    models = loader.load_all_models()
    total  = len(models)
    print(f"Available models: {total}\n")

    # Run on 2, 4, 6, 8 (or fewer if dataset is smaller)
    sizes = [n for n in [2, 4, 6, 8] if n <= total]
    if total not in sizes and total > 0:
        sizes.append(total)
    sizes = sorted(set(sizes))

    all_results = []
    for n in sizes:
        print(f"  Running benchmark: {n} models …", end=" ", flush=True)
        try:
            r = benchmark_n_models(models, n, MIN_SUPPORT)
            all_results.append(r)
            print(
                f"{r['n_patterns']:>6} patterns  |  "
                f"mine={r['t_mining']:.2f}s  total={r['t_total']:.2f}s"
            )
        except Exception as e:
            print(f"FAILED: {e}")

    # Print table
    print(f"\n{'='*80}")
    print(f"{'Models':<10}{'#Patterns':<12}{'Build(s)':<12}{'Export(s)':<12}"
          f"{'Mine(s)':<12}{'Parse(s)':<12}{'Cluster(s)':<12}{'Total(s)'}")
    print("-" * 80)
    for r in all_results:
        print(
            f"{r['n_models']:<10}{r['n_patterns']:<12}"
            f"{r['t_build_graphs']:<12}{r['t_export']:<12}"
            f"{r['t_mining']:<12}{r['t_parse']:<12}"
            f"{r['t_cluster']:<12}{r['t_total']}"
        )

    # Export CSV
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(BENCH_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nBenchmark results saved → {BENCH_CSV}")


if __name__ == "__main__":
    main()
