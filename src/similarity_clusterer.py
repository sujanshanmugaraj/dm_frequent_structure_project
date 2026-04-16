"""
similarity_clusterer.py
Implements threshold-based pattern clustering using pairwise Jaccard similarity,
matching graphClustering1.py from the parent CM-Mining repository.

Jaccard similarity is computed on the label-type "fingerprint" of each pattern:
  - frozenset of node label names
  - frozenset of edge label names

Two patterns are placed in the same cluster if their similarity >= threshold.
This is a greedy single-link grouping (not KMeans) — it produces variable-size
clusters that reflect structural similarity rather than a fixed K.
"""

import os
import csv
from typing import List, Dict, Any, Tuple

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


class SimilarityClusterer:
    """
    Computes pairwise Jaccard similarity between mined patterns and
    groups them using a user-supplied similarity threshold.
    """

    def __init__(self, threshold: float = 0.7):
        """
        Parameters
        ----------
        threshold : float
            Minimum similarity (0.0–1.0) for two patterns to be in the same cluster.
            0.7 is a good default — matches the paper's experiments.
        """
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Feature fingerprinting
    # ------------------------------------------------------------------

    @staticmethod
    def _fingerprint(pattern: Dict[str, Any]) -> Tuple[frozenset, frozenset]:
        """
        Return (node_label_set, edge_label_set) for a pattern.
        Using *sets* deliberately so order doesn't matter — two patterns that
        have the same node/edge type vocabulary are structurally similar.
        """
        node_labels = frozenset(v["label_name"] for v in pattern.get("vertices", []))
        edge_labels = frozenset(e["label_name"] for e in pattern.get("edges", []))
        return node_labels, edge_labels

    @staticmethod
    def _jaccard(set_a: frozenset, set_b: frozenset) -> float:
        """Jaccard similarity between two sets."""
        union = set_a | set_b
        if not union:
            return 1.0  # both empty → identical
        return len(set_a & set_b) / len(union)

    def compute_similarity_score(
        self,
        pattern_a: Dict[str, Any],
        pattern_b: Dict[str, Any],
    ) -> float:
        """
        Combined Jaccard similarity: average of node-label Jaccard and
        edge-label Jaccard.  Range [0, 1].
        """
        na, ea = self._fingerprint(pattern_a)
        nb, eb = self._fingerprint(pattern_b)
        node_sim = self._jaccard(na, nb)
        edge_sim = self._jaccard(ea, eb)
        return (node_sim + edge_sim) / 2.0

    # ------------------------------------------------------------------
    # Similarity matrix
    # ------------------------------------------------------------------

    def compute_similarity_matrix(
        self,
        patterns: List[Dict[str, Any]],
    ) -> List[List[float]]:
        """
        Compute full N×N pairwise similarity matrix.
        Returns a list-of-lists (no numpy dependency required).
        """
        n = len(patterns)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            matrix[i][i] = 1.0
            for j in range(i + 1, n):
                sim = self.compute_similarity_score(patterns[i], patterns[j])
                matrix[i][j] = sim
                matrix[j][i] = sim
        return matrix

    # ------------------------------------------------------------------
    # Threshold-based grouping (greedy single-link)
    # ------------------------------------------------------------------

    def group_by_threshold(
        self,
        patterns: List[Dict[str, Any]],
        matrix: List[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Assign a `sim_cluster` label to each pattern via greedy grouping:
          - Iterate over each pattern in order.
          - If it is similar (>= threshold) to any pattern already in a group,
            assign it to that group; otherwise start a new group.
        Modifies patterns in-place (adds 'sim_cluster' key).
        Returns the same list.
        """
        if matrix is None:
            matrix = self.compute_similarity_matrix(patterns)

        n = len(patterns)
        labels = [-1] * n
        next_cluster = 0

        for i in range(n):
            if labels[i] != -1:
                continue
            # Start new cluster
            labels[i] = next_cluster
            for j in range(i + 1, n):
                if labels[j] == -1 and matrix[i][j] >= self.threshold:
                    labels[j] = next_cluster
            next_cluster += 1

        for pattern, label in zip(patterns, labels):
            pattern["sim_cluster"] = int(label)

        total_clusters = len(set(labels))
        print(
            f"[SimilarityClusterer] threshold={self.threshold:.2f} → "
            f"{total_clusters} similarity-clusters for {n} patterns."
        )
        return patterns

    # ------------------------------------------------------------------
    # Convenience: cluster + return matrix together
    # ------------------------------------------------------------------

    def cluster(
        self,
        patterns: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[List[float]]]:
        """
        Run the full pipeline:
          1. Compute similarity matrix
          2. Group by threshold
        Returns (patterns_with_sim_cluster, similarity_matrix).
        """
        if not patterns:
            print("[SimilarityClusterer] No patterns to cluster.")
            return patterns, []
        matrix = self.compute_similarity_matrix(patterns)
        patterns = self.group_by_threshold(patterns, matrix)
        return patterns, matrix

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_matrix_csv(
        self,
        patterns: List[Dict[str, Any]],
        matrix: List[List[float]],
        output_file: str,
    ) -> None:
        """Save the similarity matrix as a CSV with pattern-ID headers."""
        if not patterns or not matrix:
            return
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        ids = [str(p["pattern_id"]) for p in patterns]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([""] + ids)
            for i, row in enumerate(matrix):
                writer.writerow([ids[i]] + [round(v, 4) for v in row])
        print(f"[SimilarityClusterer] Similarity matrix saved to: {output_file}")

    def export_cluster_csv(
        self,
        patterns: List[Dict[str, Any]],
        output_file: str,
    ) -> None:
        """Save pattern_id → sim_cluster mapping as CSV."""
        if not patterns:
            return
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["pattern_id", "support", "sim_cluster"])
            writer.writeheader()
            for p in patterns:
                writer.writerow({
                    "pattern_id": p["pattern_id"],
                    "support": p.get("support", ""),
                    "sim_cluster": p.get("sim_cluster", ""),
                })
        print(f"[SimilarityClusterer] Sim-cluster CSV saved to: {output_file}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def print_summary(self, patterns: List[Dict[str, Any]]) -> None:
        """Print a formatted summary of similarity clusters."""
        clusters: Dict[int, List[Dict]] = {}
        for p in patterns:
            cid = p.get("sim_cluster", -1)
            clusters.setdefault(cid, []).append(p)

        print("\nSimilarity Cluster Summary")
        print("=" * 65)
        print(f"  Threshold : {self.threshold:.2f}")
        print(f"  Clusters  : {len(clusters)}")
        print("-" * 65)
        print(f"{'Cluster':<12}{'# Patterns':<14}{'Avg Support':<14}{'Node Types'}")
        print("-" * 65)
        for cid in sorted(clusters.keys()):
            group = clusters[cid]
            n = len(group)
            avg_sup = sum(p.get("support") or 0 for p in group) / n
            # Collect all node-type sets used in this cluster
            all_nodes: set = set()
            for p in group:
                all_nodes |= {v["label_name"] for v in p.get("vertices", [])}
            print(f"{cid:<12}{n:<14}{avg_sup:<14.2f}{', '.join(sorted(all_nodes))}")
