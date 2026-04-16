"""
cluster_evaluator.py
Computes cluster quality metrics matching Experiment 3 from the parent
CM-Mining paper (test_confusionmatrix.py).

Metrics:
  1. Silhouette Score         – how well separated are the clusters
  2. Davies-Bouldin Index     – lower is better (compact, separated clusters)
  3. Calinski-Harabasz Score  – variance ratio criterion
  4. Confusion Matrix         – KMeans clusters vs. known-pattern categories
  5. Cluster Purity           – fraction of dominant class per cluster

All results are exported to output/cluster_quality.csv and printed to console.
"""

import os
import csv
from typing import List, Dict, Any, Optional

try:
    import numpy as np
    from sklearn.metrics import (
        silhouette_score,
        davies_bouldin_score,
        calinski_harabasz_score,
        confusion_matrix,
    )
    from sklearn.preprocessing import LabelEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────────────
# Feature name must match PatternClusterer.FEATURE_NAMES
# ──────────────────────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "num_vertices", "num_edges",
    "num_class_nodes", "num_assoc_nodes", "num_gen_nodes",
    "num_source_edges", "num_target_edges", "graph_density",
]


class ClusterEvaluator:
    """
    Evaluates the quality of KMeans clusters produced by PatternClusterer,
    and validates them against known-pattern labels from KnownPatternMatcher.
    """

    # ------------------------------------------------------------------
    # Build feature matrix from patterns (after PatternClusterer.cluster())
    # ------------------------------------------------------------------

    @staticmethod
    def _feature_matrix(patterns: List[Dict[str, Any]]):
        """Extract 8-dim feature matrix from patterns (requires 'features' key)."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required. pip install scikit-learn")
        rows = []
        for p in patterns:
            feat = p.get("features", {})
            rows.append([feat.get(f, 0.0) for f in FEATURE_NAMES])
        return np.array(rows, dtype=float)

    # ------------------------------------------------------------------
    # Internal quality metrics (no ground truth needed)
    # ------------------------------------------------------------------

    def compute_internal_metrics(
        self,
        patterns: List[Dict[str, Any]],
        cluster_key: str = "cluster",
    ) -> Dict[str, float]:
        """
        Compute Silhouette, Davies-Bouldin, Calinski-Harabasz scores.
        Requires at least 2 clusters and 2 samples.
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required.")

        valid = [p for p in patterns
                 if p.get(cluster_key) is not None
                 and p.get("features")]
        if len(valid) < 4:
            print("[ClusterEvaluator] Not enough patterns for internal metrics.")
            return {}

        X      = self._feature_matrix(valid)
        labels = np.array([p[cluster_key] for p in valid])

        if len(set(labels)) < 2:
            print("[ClusterEvaluator] Only 1 cluster — cannot compute metrics.")
            return {}

        sil = float(silhouette_score(X, labels))
        dbi = float(davies_bouldin_score(X, labels))
        chi = float(calinski_harabasz_score(X, labels))

        return {
            "silhouette_score":        round(sil, 4),
            "davies_bouldin_index":    round(dbi, 4),
            "calinski_harabasz_score": round(chi, 4),
        }

    # ------------------------------------------------------------------
    # External quality: confusion matrix vs known patterns
    # ------------------------------------------------------------------

    def compute_confusion_matrix(
        self,
        patterns: List[Dict[str, Any]],
        cluster_key: str = "cluster",
    ):
        """
        Build confusion matrix between KMeans cluster labels and
        known_pattern labels (from KnownPatternMatcher).

        Returns (cm_array, cluster_labels, pattern_labels) or (None, [], []).
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required.")

        valid = [p for p in patterns
                 if p.get(cluster_key) is not None
                 and p.get("known_pattern")]
        if len(valid) < 2:
            print("[ClusterEvaluator] Need known_pattern tags for confusion matrix.")
            return None, [], []

        cluster_ids    = [p[cluster_key] for p in valid]
        pattern_labels = [p["known_pattern"] for p in valid]

        le    = LabelEncoder()
        truth = le.fit_transform(pattern_labels)
        cm    = confusion_matrix(truth, cluster_ids)

        return cm, le.classes_.tolist(), sorted(set(cluster_ids))

    # ------------------------------------------------------------------
    # Cluster purity
    # ------------------------------------------------------------------

    @staticmethod
    def compute_purity(
        patterns: List[Dict[str, Any]],
        cluster_key: str = "cluster",
    ) -> float:
        """
        Purity = sum_k(max_j |c_k ∩ t_j|) / N
        where c_k is a cluster and t_j is a known-pattern category.
        """
        if not patterns:
            return 0.0
        cluster_map: Dict[Any, Dict[str, int]] = {}
        for p in patterns:
            cid  = p.get(cluster_key, -1)
            tag  = p.get("known_pattern", "novel")
            cluster_map.setdefault(cid, {})
            cluster_map[cid][tag] = cluster_map[cid].get(tag, 0) + 1

        correct = sum(max(counts.values()) for counts in cluster_map.values())
        return round(correct / len(patterns), 4)

    # ------------------------------------------------------------------
    # Full evaluation run
    # ------------------------------------------------------------------

    def evaluate(
        self,
        patterns: List[Dict[str, Any]],
        cluster_key: str = "cluster",
        output_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run all evaluations and return a results dict.
        Also exports CSV if output_file is given.
        """
        results: Dict[str, Any] = {}

        # Internal metrics
        try:
            internal = self.compute_internal_metrics(patterns, cluster_key)
            results.update(internal)
        except Exception as e:
            print(f"[ClusterEvaluator] Internal metrics failed: {e}")

        # Purity (only if known_pattern tags present)
        has_tags = any(p.get("known_pattern") for p in patterns)
        if has_tags:
            purity = self.compute_purity(patterns, cluster_key)
            results["cluster_purity"] = purity

        if output_file:
            self._export_csv(results, output_file)

        return results

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export_csv(self, results: Dict[str, Any], output_file: str) -> None:
        if not results:
            return
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in results.items():
                writer.writerow([k, v])
        print(f"[ClusterEvaluator] Quality metrics saved to: {output_file}")

    def export_confusion_matrix_csv(
        self,
        patterns: List[Dict[str, Any]],
        output_file: str,
        cluster_key: str = "cluster",
    ) -> None:
        """Save the confusion matrix as a CSV."""
        cm, class_labels, cluster_ids = self.compute_confusion_matrix(
            patterns, cluster_key
        )
        if cm is None:
            return
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Header: cluster IDs
            writer.writerow(["known_pattern \\ cluster"] + [f"C{i}" for i in cluster_ids])
            for i, label in enumerate(class_labels):
                writer.writerow([label] + list(cm[i]) if i < len(cm) else [label])
        print(f"[ClusterEvaluator] Confusion matrix saved to: {output_file}")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------

    def print_summary(self, results: Dict[str, Any]) -> None:
        if not results:
            print("[ClusterEvaluator] No results to display.")
            return
        print("\nCluster Quality Metrics")
        print("=" * 55)
        metric_labels = {
            "silhouette_score":        ("Silhouette Score",         "→ closer to 1.0 is better"),
            "davies_bouldin_index":    ("Davies-Bouldin Index",     "→ lower is better"),
            "calinski_harabasz_score": ("Calinski-Harabasz Score",  "→ higher is better"),
            "cluster_purity":          ("Cluster Purity",           "→ closer to 1.0 is better"),
        }
        for key, value in results.items():
            label, hint = metric_labels.get(key, (key, ""))
            print(f"  {label:<30} {value:>8}  {hint}")
        print("=" * 55)
