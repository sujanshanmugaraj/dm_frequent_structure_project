from src.data_loader import ConceptualModelLoader
from src.graph_builder import GraphBuilder
from src.graph_exporter import GSpanExporter
from src.gspan_runner import GSpanRunner
from src.pattern_parser import GSpanPatternParser
from src.visualizer import PatternVisualizer
from src.evaluation import Evaluator
from src.report_exporter import ReportExporter
import os


def filter_meaningful_patterns(patterns, min_vertices=3, min_edges=2):
    filtered = []
    for pattern in patterns:
        if len(pattern["vertices"]) >= min_vertices and len(pattern["edges"]) >= min_edges:
            filtered.append(pattern)
    return filtered


def main():
    data_dir = "data"
    output_dir = "output"
    patterns_dir = os.path.join(output_dir, "patterns")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(patterns_dir, exist_ok=True)

    loader = ConceptualModelLoader(data_dir)

    # Load models
    models = loader.load_all_models()
    print(f"Loaded {len(models)} models successfully.")

    # Print dataset summary
    loader.print_summary(models)

    # Validate models
    validation_results = loader.validate_all_models(models)

    print("\nValidation Results")
    print("=" * 50)

    has_errors = False
    for model_id, errors in validation_results.items():
        if errors:
            has_errors = True
            print(f"\nModel: {model_id}")
            for err in errors:
                print(f"  - {err}")

    if has_errors:
        print("\nFix validation errors before graph conversion.")
        return
    else:
        print("All models are valid.")

    # Build graphs
    builder = GraphBuilder()
    graphs = builder.build_all_graphs(models)
    print(f"\nBuilt {len(graphs)} graphs successfully.")

    if graphs:
        builder.print_graph_summary(graphs[0])

    # Export graphs to gSpan format
    exporter = GSpanExporter()
    exporter.print_label_mappings()

    gspan_input_file = os.path.join(output_dir, "graphs_gspan.txt")
    exporter.export_all_graphs(graphs, gspan_input_file)

    print(f"\nGraphs exported to gSpan format successfully.")
    print(f"Output file: {gspan_input_file}")

    # Run initial gSpan mining
    gspan_output_file = os.path.join(output_dir, "gspan_patterns.txt")
    runner = GSpanRunner(min_support=2)
    run_info = runner.run_gspan(
        input_file=gspan_input_file,
        output_file=gspan_output_file,
        min_num_vertices=2,
        verbose=True
    )

    print(f"\nInitial mining runtime: {run_info['runtime_seconds']:.4f} seconds")
    print(f"Frequent patterns saved to: {gspan_output_file}")

    # Parse patterns
    parser = GSpanPatternParser()
    patterns = parser.parse_patterns(gspan_output_file)
    ranked_patterns = parser.rank_patterns(patterns)

    print(f"\nTotal parsed patterns: {len(ranked_patterns)}")
    parser.print_pattern_summary(ranked_patterns, top_k=10)

    # Filter meaningful patterns
    meaningful_patterns = filter_meaningful_patterns(
        ranked_patterns,
        min_vertices=3,
        min_edges=2
    )

    print(f"\nMeaningful patterns after filtering: {len(meaningful_patterns)}")

    # Visualize results
    visualizer = PatternVisualizer()

    if graphs:
        sample_graph_path = os.path.join(output_dir, "sample_original_graph.png")
        visualizer.visualize_original_graph(
            graphs[0],
            output_path=sample_graph_path,
            show=False
        )
        print(f"Saved original graph visualization to: {sample_graph_path}")

    visualizer.visualize_top_k_patterns(
        meaningful_patterns,
        output_dir=patterns_dir,
        top_k=5
    )
    print(f"Saved top pattern visualizations to: {patterns_dir}")

    # Evaluation across multiple support values
    evaluator = Evaluator()
    support_values = [2, 3, 4, 5]

    evaluation_results = evaluator.evaluate_support_values(
        input_file=gspan_input_file,
        output_dir=output_dir,
        support_values=support_values
    )

    evaluator.print_results_table(evaluation_results)

    # Export report tables
    report_exporter = ReportExporter()

    evaluation_csv = os.path.join(output_dir, "evaluation_results.csv")
    report_exporter.save_evaluation_results(evaluation_results, evaluation_csv)
    print(f"Saved evaluation table to: {evaluation_csv}")

    top_patterns_csv = os.path.join(output_dir, "top_patterns_summary.csv")
    report_exporter.save_pattern_summary(ranked_patterns, top_patterns_csv, top_k=10)
    print(f"Saved top pattern summary to: {top_patterns_csv}")


if __name__ == "__main__":
    main()