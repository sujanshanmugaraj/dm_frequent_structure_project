"""
graph_exporter.py
Converts NetworkX DiGraphs to gSpan format (.txt).

Now supports optional label filtering (matching generateinput.py from
the parent CM-Mining repo):
  - include_node_types : list of node label strings to keep (None = all)
  - include_edge_types : list of edge label strings to keep (None = all)

If a node type is excluded, its node AND all edges incident to it are dropped.
If an edge type is excluded, only that edge is dropped (nodes remain).
"""

from typing import List, Dict, Tuple, Optional, Set
import networkx as nx


class GSpanExporter:
    def __init__(
        self,
        include_node_types: Optional[List[str]] = None,
        include_edge_types: Optional[List[str]] = None,
    ):
        """
        Parameters
        ----------
        include_node_types : list[str] | None
            Whitelist of node label names to keep, e.g. ["Class", "Association"].
            None means keep all.
        include_edge_types : list[str] | None
            Whitelist of edge label names to keep, e.g. ["source", "target"].
            None means keep all.
        """
        self.node_label_map: Dict[str, int] = {
            "Class":           1,
            "Association":     2,
            "Generalization":  3,
        }
        self.edge_label_map: Dict[str, int] = {
            "source":  1,
            "target":  2,
            "child":   3,
            "parent":  4,
        }

        # Filtering — None means "allow all"
        self.include_node_types: Optional[Set[str]] = (
            set(include_node_types) if include_node_types is not None else None
        )
        self.include_edge_types: Optional[Set[str]] = (
            set(include_edge_types) if include_edge_types is not None else None
        )

    # ------------------------------------------------------------------
    # Filtering helpers
    # ------------------------------------------------------------------

    def _allowed_node(self, label: str) -> bool:
        if self.include_node_types is None:
            return True
        return label in self.include_node_types

    def _allowed_edge(self, label: str) -> bool:
        if self.include_edge_types is None:
            return True
        return label in self.include_edge_types

    def _filter_graph(self, graph: nx.DiGraph) -> nx.DiGraph:
        """
        Return a subgraph with only the allowed node/edge types.
        Matches process_graphs() from CM-Mining's generateinput.py.
        """
        if self.include_node_types is None and self.include_edge_types is None:
            return graph  # no filtering needed

        G = nx.DiGraph(**graph.graph)

        # Add allowed nodes
        for node, attrs in graph.nodes(data=True):
            if self._allowed_node(attrs.get("label", "")):
                G.add_node(node, **attrs)

        # Add allowed edges (only between kept nodes)
        for u, v, attrs in graph.edges(data=True):
            if u in G and v in G and self._allowed_edge(attrs.get("label", "")):
                G.add_edge(u, v, **attrs)

        return G

    # ------------------------------------------------------------------
    # Node ID relabelling
    # ------------------------------------------------------------------

    def relabel_graph_nodes(self, graph: nx.DiGraph) -> Tuple[Dict, Dict]:
        """Convert original node IDs to sequential integers required by gSpan."""
        original_to_new: Dict = {}
        new_to_original: Dict = {}
        for new_id, original_id in enumerate(graph.nodes()):
            original_to_new[original_id] = new_id
            new_to_original[new_id] = original_id
        return original_to_new, new_to_original

    # ------------------------------------------------------------------
    # Format a single graph
    # ------------------------------------------------------------------

    def graph_to_gspan_format(self, graph_id: int, graph: nx.DiGraph) -> str:
        filtered = self._filter_graph(graph)

        # Skip graphs that become empty after filtering
        if filtered.number_of_nodes() == 0:
            return ""

        lines = [f"t # {graph_id}"]
        original_to_new, _ = self.relabel_graph_nodes(filtered)

        for original_node_id, attrs in filtered.nodes(data=True):
            new_node_id    = original_to_new[original_node_id]
            node_label_txt = attrs["label"]
            node_label_int = self.node_label_map.get(node_label_txt, 0)
            lines.append(f"v {new_node_id} {node_label_int}")

        for u, v, attrs in filtered.edges(data=True):
            new_u          = original_to_new[u]
            new_v          = original_to_new[v]
            edge_label_txt = attrs["label"]
            edge_label_int = self.edge_label_map.get(edge_label_txt, 0)
            lines.append(f"e {new_u} {new_v} {edge_label_int}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Export all graphs
    # ------------------------------------------------------------------

    def export_all_graphs(self, graphs: List[nx.DiGraph], output_file: str) -> None:
        all_lines = []
        graph_id  = 0
        skipped   = 0

        for graph in graphs:
            text = self.graph_to_gspan_format(graph_id, graph)
            if text:
                all_lines.append(text)
                graph_id += 1
            else:
                skipped += 1

        all_lines.append("t # -1")   # end marker

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(all_lines))

        if skipped:
            print(f"[GSpanExporter] Skipped {skipped} empty graphs after filtering.")
        print(f"[GSpanExporter] Exported {graph_id} graphs to: {output_file}")

    # ------------------------------------------------------------------
    # Info helpers
    # ------------------------------------------------------------------

    def print_label_mappings(self) -> None:
        print("\nNode Label Encoding:")
        for k, v in self.node_label_map.items():
            allowed = (
                "[Y]" if self.include_node_types is None or k in self.include_node_types
                else "[N] (filtered)"
            )
            print(f"  {k} -> {v}  {allowed}")

        print("\nEdge Label Encoding:")
        for k, v in self.edge_label_map.items():
            allowed = (
                "[Y]" if self.include_edge_types is None or k in self.include_edge_types
                else "[N] (filtered)"
            )
            print(f"  {k} -> {v}  {allowed}")

    def set_node_filter(self, node_types: Optional[List[str]]) -> None:
        """Dynamically update the node type whitelist."""
        self.include_node_types = set(node_types) if node_types is not None else None

    def set_edge_filter(self, edge_types: Optional[List[str]]) -> None:
        """Dynamically update the edge type whitelist."""
        self.include_edge_types = set(edge_types) if edge_types is not None else None