import os
from typing import List, Dict, Any
import networkx as nx
import matplotlib.pyplot as plt


class PatternVisualizer:
    def __init__(self):
        pass

    def pattern_to_nx_graph(self, pattern: Dict[str, Any]) -> nx.DiGraph:
        G = nx.DiGraph()

        for vertex in pattern["vertices"]:
            G.add_node(
                vertex["vertex_id"],
                label=vertex["label_name"]
            )

        for edge in pattern["edges"]:
            G.add_edge(
                edge["source"],
                edge["target"],
                label=edge["label_name"]
            )

        return G

    def draw_pattern(
        self,
        pattern: Dict[str, Any],
        output_path: str = None,
        show: bool = False
    ) -> None:
        G = self.pattern_to_nx_graph(pattern)

        plt.figure(figsize=(8, 6))
        pos = nx.spring_layout(G, seed=42)

        node_labels = {
            node: G.nodes[node]["label"]
            for node in G.nodes()
        }

        edge_labels = {
            (u, v): data["label"]
            for u, v, data in G.edges(data=True)
        }

        nx.draw(
            G,
            pos,
            with_labels=True,
            labels=node_labels,
            node_size=2500,
            font_size=9
        )

        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            font_size=8
        )

        plt.title(
            f"Pattern ID: {pattern['pattern_id']} | "
            f"Support: {pattern['support']} | "
            f"Nodes: {len(pattern['vertices'])} | "
            f"Edges: {len(pattern['edges'])}"
        )
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")

        if show:
            plt.show()

        plt.close()

    def visualize_pattern(
        self,
        pattern: Dict[str, Any],
        output_path: str = None,
        show: bool = False
    ) -> None:
        """Alias for draw_pattern — used by the dashboard."""
        self.draw_pattern(pattern, output_path=output_path, show=show)

    def visualize_top_k_patterns(
        self,
        patterns: List[Dict[str, Any]],
        output_dir: str,
        top_k: int = 5
    ) -> None:
        os.makedirs(output_dir, exist_ok=True)

        for pattern in patterns[:top_k]:
            filename = (
                f"pattern_{pattern['pattern_id']}"
                f"_support_{pattern['support']}"
                f"_nodes_{len(pattern['vertices'])}.png"
            )
            output_path = os.path.join(output_dir, filename)
            self.draw_pattern(pattern, output_path=output_path, show=False)

    def visualize_original_graph(
        self,
        graph: nx.DiGraph,
        output_path: str = None,
        show: bool = False
    ) -> None:
        plt.figure(figsize=(10, 7))
        pos = nx.spring_layout(graph, seed=42)

        node_labels = {}
        for node, attrs in graph.nodes(data=True):
            node_labels[node] = f"{node}\n{attrs.get('label', '')}\n{attrs.get('name', '')}"

        edge_labels = {
            (u, v): data["label"]
            for u, v, data in graph.edges(data=True)
        }

        nx.draw(
            graph,
            pos,
            with_labels=True,
            labels=node_labels,
            node_size=2500,
            font_size=8
        )

        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=8
        )

        plt.title(f"Original Graph: {graph.graph.get('model_id', 'unknown')}")
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")

        if show:
            plt.show()

        plt.close()