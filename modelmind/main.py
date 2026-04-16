"""
ModelMind — Main Pipeline Orchestrator
Runs all 5 modules and saves results to output/
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

from modules.module1_pattern_discovery import run_pattern_discovery
from modules.module2_quality_scorer    import run_quality_analysis
from modules.module3_antipattern_detector import run_antipattern_detection
from modules.module4_recommendation    import run_recommendations
from modules.module5_pattern_library   import run_pattern_library


def save_json(obj, path):
    """Save JSON-serializable subset"""
    def make_serializable(o):
        if isinstance(o, dict):
            return {k: make_serializable(v) for k, v in o.items()
                    if not callable(v) and k not in ("graphs","models","pattern_library",
                                                      "similarity_searcher","cf_recommender",
                                                      "linkage_matrix")}
        if isinstance(o, list):
            return [make_serializable(i) for i in o]
        if isinstance(o, (int, float, str, bool, type(None))):
            return o
        return str(o)
    with open(path, "w") as f:
        json.dump(make_serializable(obj), f, indent=2)


def run_full_pipeline(data_dir="data", min_support=3, min_nodes=3, force=False):
    cache_file = "output/pipeline_results.json"

    if not force and os.path.exists(cache_file):
        print("📂 Loading cached results (use --force to rerun)")
        with open(cache_file) as f:
            return json.load(f)

    os.makedirs("output", exist_ok=True)
    print("\n" + "="*60)
    print("  🧠 ModelMind — Intelligent Model Analysis Platform")
    print("="*60)
    t_start = time.time()

    # Module 1
    r1 = run_pattern_discovery(data_dir, min_support, min_nodes)

    # Module 2
    r2 = run_quality_analysis(r1["metadata"], r1["features"])

    # Module 3
    r3 = run_antipattern_detection(r1["features"], r1["metadata"])

    # Module 4
    r4 = run_recommendations(r1["features"], r1["metadata"], r2["quality_scores"])

    # Module 5
    r5 = run_pattern_library(r1["features"], r1["metadata"], r1["patterns"])

    total_time = round(time.time() - t_start, 2)
    print(f"\n✅ Pipeline complete in {total_time}s")

    results = {
        "pipeline_meta": {
            "total_time": total_time,
            "n_models": len(r1["models"]),
            "n_patterns": len(r1["patterns"]),
            "min_support": min_support,
            "min_nodes": min_nodes
        },
        "module1": {
            "patterns": r1["patterns"],
            "metadata": r1["metadata"],
            "features": r1["features"],
            "elapsed": r1["elapsed"]
        },
        "module2": {
            "association_rules": r2["association_rules"],
            "anomaly_results": r2["anomaly_results"],
            "quality_scores": r2["quality_scores"],
            "avg_quality_score": r2["avg_quality_score"],
            "n_anomalies": r2["n_anomalies"]
        },
        "module3": {
            "rule_based": r3["rule_based"],
            "ml_predictions": r3["ml_predictions"],
            "training_results": r3["training_results"],
            "anti_pattern_definitions": r3["anti_pattern_definitions"],
            "n_antipattern_models": r3["n_antipattern_models"]
        },
        "module4": {
            "sequential_patterns": r4["sequential_patterns"],
            "recommendations": r4["recommendations"]
        },
        "module5": {
            "cluster_labels": r5["cluster_labels"],
            "cluster_stats": r5["cluster_stats"],
            "pca_points": r5["pca_points"],
            "pca_explained": r5["pca_explained"],
            "tsne_points": r5["tsne_points"],
            "multilevel_mining": r5["multilevel_mining"],
            "pattern_catalog": r5["pattern_catalog"],
            "enriched_metadata": r5["enriched_metadata"]
        }
    }

    save_json(results, cache_file)
    print(f"💾 Results saved to {cache_file}")

    # Save individual module outputs
    for mod, data in results.items():
        if mod.startswith("module"):
            save_json(data, f"output/{mod}_results.json")

    return results


if __name__ == "__main__":
    force = "--force" in sys.argv
    results = run_full_pipeline(force=force)
    pm = results["pipeline_meta"]
    print(f"\n📊 Summary:")
    print(f"  Models analyzed:    {pm['n_models']}")
    print(f"  Patterns found:     {pm['n_patterns']}")
    print(f"  Avg quality score:  {results['module2']['avg_quality_score']}/100")
    print(f"  Anti-pattern models:{results['module3']['n_antipattern_models']}")
    print(f"  Association rules:  {len(results['module2']['association_rules'])}")
    print(f"  Sequential patterns:{len(results['module4']['sequential_patterns'])}")
    print(f"  Total time:         {pm['total_time']}s")
