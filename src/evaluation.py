import os
from typing import List, Dict, Any
from src.gspan_runner import GSpanRunner
from src.pattern_parser import GSpanPatternParser


class Evaluator:
    def __init__(self):
        self.parser = GSpanPatternParser()

    def filter_meaningful_patterns(self, patterns: List[Dict[str, Any]], min_vertices=3, min_edges=2):
        filtered = []
        for pattern in patterns:
            if len(pattern["vertices"]) >= min_vertices and len(pattern["edges"]) >= min_edges:
                filtered.append(pattern)
        return filtered

    def evaluate_support_values(
        self,
        input_file: str,
        output_dir: str,
        support_values: List[int],
        force_remine: bool = False
    ) -> List[Dict[str, Any]]:
        results = []

        for support in support_values:
            output_file = os.path.join(output_dir, f"gspan_patterns_support_{support}.txt")

            # Use cached file if it exists and force_remine is False
            if os.path.exists(output_file) and not force_remine:
                print(f"\n[Cache] Support={support}: reusing {output_file}")
                run_info = {"runtime_seconds": 0.0}
            else:
                print(f"\nRunning evaluation for min_support = {support}")
                runner = GSpanRunner(min_support=support)
                run_info = runner.run_gspan(
                    input_file=input_file,
                    output_file=output_file,
                    min_num_vertices=2,
                    verbose=False
                )

            patterns = self.parser.parse_patterns(output_file)
            ranked_patterns = self.parser.rank_patterns(patterns)
            meaningful_patterns = self.filter_meaningful_patterns(ranked_patterns)

            max_vertices = max((len(p["vertices"]) for p in ranked_patterns), default=0)
            max_edges = max((len(p["edges"]) for p in ranked_patterns), default=0)

            result = {
                "min_support": support,
                "total_patterns": len(ranked_patterns),
                "meaningful_patterns": len(meaningful_patterns),
                "max_vertices": max_vertices,
                "max_edges": max_edges,
                "runtime_seconds": round(run_info["runtime_seconds"], 4)
            }

            results.append(result)

        return results

    def print_results_table(self, results: List[Dict[str, Any]]) -> None:
        print("\nEvaluation Results")
        print("=" * 95)
        print(
            f"{'Support':<12}"
            f"{'Total Patterns':<18}"
            f"{'Meaningful':<15}"
            f"{'Max Vertices':<15}"
            f"{'Max Edges':<12}"
            f"{'Runtime (s)':<12}"
        )
        print("-" * 95)

        for r in results:
            print(
                f"{r['min_support']:<12}"
                f"{r['total_patterns']:<18}"
                f"{r['meaningful_patterns']:<15}"
                f"{r['max_vertices']:<15}"
                f"{r['max_edges']:<12}"
                f"{r['runtime_seconds']:<12}"
            )