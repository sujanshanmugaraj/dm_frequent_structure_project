import csv
import os
from typing import List, Dict, Any


class ReportExporter:
    def __init__(self):
        pass

    def save_evaluation_results(self, results: List[Dict[str, Any]], output_file: str) -> None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        fieldnames = [
            "min_support",
            "total_patterns",
            "meaningful_patterns",
            "max_vertices",
            "max_edges",
            "runtime_seconds"
        ]

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                writer.writerow(row)

    def save_pattern_summary(self, patterns: List[Dict[str, Any]], output_file: str, top_k: int = 10) -> None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        fieldnames = [
            "pattern_id",
            "support",
            "num_vertices",
            "num_edges",
            "node_labels",
            "edge_labels"
        ]

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for pattern in patterns[:top_k]:
                node_labels = [v["label_name"] for v in pattern["vertices"]]
                edge_labels = [e["label_name"] for e in pattern["edges"]]

                writer.writerow({
                    "pattern_id": pattern["pattern_id"],
                    "support": pattern["support"],
                    "num_vertices": len(pattern["vertices"]),
                    "num_edges": len(pattern["edges"]),
                    "node_labels": " | ".join(node_labels),
                    "edge_labels": " | ".join(edge_labels)
                })