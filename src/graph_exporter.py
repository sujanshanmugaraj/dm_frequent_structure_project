from typing import List, Dict, Tuple
import networkx as nx


class GSpanExporter:
    def __init__(self):
        self.node_label_map = {
            "Class": 1,
            "Association": 2,
            "Generalization": 3
        }

        self.edge_label_map = {
            "source": 1,
            "target": 2,
            "child": 3,
            "parent": 4
        }

    def relabel_graph_nodes(self, graph: nx.DiGraph) -> Tuple[Dict[str, int], Dict[int, str]]:
        """
        Convert original node IDs like C1, A1 into sequential integer IDs required by gSpan.
        """
        original_to_new = {}
        new_to_original = {}

        for new_id, original_id in enumerate(graph.nodes()):
            original_to_new[original_id] = new_id
            new_to_original[new_id] = original_id

        return original_to_new, new_to_original

    def graph_to_gspan_format(self, graph_id: int, graph: nx.DiGraph) -> str:
        lines = [f"t # {graph_id}"]

        original_to_new, _ = self.relabel_graph_nodes(graph)

        # Export vertices
        for original_node_id, attrs in graph.nodes(data=True):
            new_node_id = original_to_new[original_node_id]
            node_label_text = attrs["label"]
            node_label_int = self.node_label_map[node_label_text]
            lines.append(f"v {new_node_id} {node_label_int}")

        # Export edges
        for u, v, attrs in graph.edges(data=True):
            new_u = original_to_new[u]
            new_v = original_to_new[v]
            edge_label_text = attrs["label"]
            edge_label_int = self.edge_label_map[edge_label_text]
            lines.append(f"e {new_u} {new_v} {edge_label_int}")

        return "\n".join(lines)

    def export_all_graphs(self, graphs: List[nx.DiGraph], output_file: str) -> None:
        all_graph_lines = []

        for graph_id, graph in enumerate(graphs):
            graph_text = self.graph_to_gspan_format(graph_id, graph)
            all_graph_lines.append(graph_text)

        all_graph_lines.append("t # -1")  # End marker used by many gSpan implementations

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(all_graph_lines))

    def print_label_mappings(self) -> None:
        print("\nNode Label Encoding:")
        for k, v in self.node_label_map.items():
            print(f"  {k} -> {v}")

        print("\nEdge Label Encoding:")
        for k, v in self.edge_label_map.items():
            print(f"  {k} -> {v}")