import math
import csv
import os
from typing import List, Dict, Any

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class PatternClusterer:
    """
    Extracts graph feature vectors from mined gSpan patterns and
    groups them using KMeans clustering.

    Features (8 dimensions):
        1. num_vertices       - total node count
        2. num_edges          - total edge count
        3. num_class_nodes    - nodes with label 'Class'    (label_id=1)
        4. num_assoc_nodes    - nodes with label 'Association' (label_id=2)
        5. num_gen_nodes      - nodes with label 'Generalization' (label_id=3)
        6. num_source_edges   - edges with label 'source'   (label_id=1)
        7. num_target_edges   - edges with label 'target'   (label_id=2)
        8. graph_density      - 2*E / (V*(V-1)), clamped to [0,1]
    """

    FEATURE_NAMES = [
        "num_vertices",
        "num_edges",
        "num_class_nodes",
        "num_assoc_nodes",
        "num_gen_nodes",
        "num_source_edges",
        "num_target_edges",
        "graph_density",
    ]

    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def extract_feature_vector(self, pattern: Dict[str, Any]) -> List[float]:
        """Return an 8-dimensional feature vector for a single pattern."""
        vertices = pattern.get("vertices", [])
        edges    = pattern.get("edges", [])

        num_v = len(vertices)
        num_e = len(edges)

        # Node type counts (label_id: 1=Class, 2=Association, 3=Generalization)
        num_class = sum(1 for v in vertices if v.get("label_id") == 1)
        num_assoc = sum(1 for v in vertices if v.get("label_id") == 2)
        num_gen   = sum(1 for v in vertices if v.get("label_id") == 3)

        # Edge type counts (label_id: 1=source, 2=target)
        num_src = sum(1 for e in edges if e.get("label_id") == 1)
        num_tgt = sum(1 for e in edges if e.get("label_id") == 2)

        # Graph density
        if num_v > 1:
            density = (2 * num_e) / (num_v * (num_v - 1))
            density = min(density, 1.0)
        else:
            density = 0.0

        return [
            float(num_v),
            float(num_e),
            float(num_class),
            float(num_assoc),
            float(num_gen),
            float(num_src),
            float(num_tgt),
            density,
        ]

    def extract_all_features(
        self, patterns: List[Dict[str, Any]]
    ) -> List[List[float]]:
        """Return a feature matrix (list of vectors) for all patterns."""
        return [self.extract_feature_vector(p) for p in patterns]

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    def cluster(
        self, patterns: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Run KMeans on the patterns.
        Attaches 'cluster' and 'features' keys to each pattern dict (in-place).
        Returns the same patterns list.
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError(
                "scikit-learn is required for clustering. "
                "Install it with: pip install scikit-learn"
            )

        if len(patterns) == 0:
            print("[PatternClusterer] No patterns to cluster.")
            return patterns

        feature_matrix = self.extract_all_features(patterns)

        # Auto-reduce K if fewer patterns than requested clusters
        k = min(self.n_clusters, len(patterns))
        if k < self.n_clusters:
            print(
                f"[PatternClusterer] Only {len(patterns)} patterns available; "
                f"reducing K from {self.n_clusters} to {k}."
            )

        # Standardise features
        scaler = StandardScaler()
        X = scaler.fit_transform(np.array(feature_matrix))

        kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(X)

        for pattern, label, fvec in zip(patterns, labels, feature_matrix):
            pattern["cluster"]  = int(label)
            pattern["features"] = dict(zip(self.FEATURE_NAMES, fvec))

        print(
            f"[PatternClusterer] Clustered {len(patterns)} patterns "
            f"into {k} clusters."
        )
        return patterns

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_cluster_csv(
        self,
        patterns: List[Dict[str, Any]],
        output_file: str,
    ) -> None:
        """
        Save every pattern with its feature vector and cluster label to CSV.
        Only works after cluster() has been called.
        """
        if not patterns:
            print("[PatternClusterer] Nothing to export.")
            return

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        fieldnames = (
            ["pattern_id", "support", "cluster"]
            + self.FEATURE_NAMES
        )

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for p in patterns:
                row = {
                    "pattern_id": p["pattern_id"],
                    "support":    p.get("support", ""),
                    "cluster":    p.get("cluster", ""),
                }
                features = p.get("features", {})
                for fname in self.FEATURE_NAMES:
                    row[fname] = round(features.get(fname, 0.0), 6)
                writer.writerow(row)

        print(f"[PatternClusterer] Cluster CSV saved to: {output_file}")

    def export_cluster_summary_csv(
        self,
        patterns: List[Dict[str, Any]],
        output_file: str,
    ) -> None:
        """
        Save one row per cluster with aggregate statistics.
        """
        if not patterns:
            return

        cluster_groups: Dict[int, List[Dict]] = {}
        for p in patterns:
            cid = p.get("cluster", -1)
            cluster_groups.setdefault(cid, []).append(p)

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        fieldnames = [
            "cluster",
            "num_patterns",
            "avg_support",
            "avg_vertices",
            "avg_edges",
            "avg_density",
        ]

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for cid in sorted(cluster_groups.keys()):
                group = cluster_groups[cid]
                n = len(group)

                avg_support  = sum(p.get("support") or 0 for p in group) / n
                avg_vertices = sum(p.get("features", {}).get("num_vertices", 0) for p in group) / n
                avg_edges    = sum(p.get("features", {}).get("num_edges", 0) for p in group) / n
                avg_density  = sum(p.get("features", {}).get("graph_density", 0) for p in group) / n

                writer.writerow({
                    "cluster":      cid,
                    "num_patterns": n,
                    "avg_support":  round(avg_support, 4),
                    "avg_vertices": round(avg_vertices, 4),
                    "avg_edges":    round(avg_edges, 4),
                    "avg_density":  round(avg_density, 6),
                })

        print(f"[PatternClusterer] Cluster summary saved to: {output_file}")

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print_cluster_summary(self, patterns: List[Dict[str, Any]]) -> None:
        """Print a formatted cluster summary to stdout."""
        cluster_groups: Dict[int, List[Dict]] = {}
        for p in patterns:
            cid = p.get("cluster", -1)
            cluster_groups.setdefault(cid, []).append(p)

        print("\nCluster Summary")
        print("=" * 70)
        print(
            f"{'Cluster':<10}"
            f"{'# Patterns':<14}"
            f"{'Avg Support':<14}"
            f"{'Avg Vertices':<15}"
            f"{'Avg Edges':<12}"
            f"{'Avg Density':<12}"
        )
        print("-" * 70)

        for cid in sorted(cluster_groups.keys()):
            group = cluster_groups[cid]
            n = len(group)
            avg_sup = sum(p.get("support") or 0 for p in group) / n
            avg_v   = sum(p.get("features", {}).get("num_vertices", 0) for p in group) / n
            avg_e   = sum(p.get("features", {}).get("num_edges", 0) for p in group) / n
            avg_d   = sum(p.get("features", {}).get("graph_density", 0) for p in group) / n

            print(
                f"{cid:<10}"
                f"{n:<14}"
                f"{avg_sup:<14.2f}"
                f"{avg_v:<15.2f}"
                f"{avg_e:<12.2f}"
                f"{avg_d:<12.4f}"
            )
