import networkx as nx
from typing import Dict, Any, List


class GraphBuilder:
    def __init__(self):
        pass

    def build_graph(self, model: Dict[str, Any]) -> nx.DiGraph:
        """
        Convert one conceptual model into a directed graph.
        """
        G = nx.DiGraph(model_id=model["model_id"])

        # Add class nodes
        for cls in model["classes"]:
            G.add_node(
                cls["id"],
                label="Class",
                name=cls["name"],
                node_type="class"
            )

        # Add association nodes and edges
        for assoc in model["associations"]:
            assoc_node_id = assoc["id"]

            G.add_node(
                assoc_node_id,
                label="Association",
                name=assoc["name"],
                node_type="association"
            )

            # source class -> association
            G.add_edge(
                assoc["source"],
                assoc_node_id,
                label="source"
            )

            # association -> target class
            G.add_edge(
                assoc_node_id,
                assoc["target"],
                label="target"
            )

        # Add generalization nodes and edges
        for gen in model["generalizations"]:
            gen_node_id = gen["id"]

            G.add_node(
                gen_node_id,
                label="Generalization",
                name="inherits",
                node_type="generalization"
            )

            # child -> generalization
            G.add_edge(
                gen["child"],
                gen_node_id,
                label="child"
            )

            # generalization -> parent
            G.add_edge(
                gen_node_id,
                gen["parent"],
                label="parent"
            )

        return G

    def build_all_graphs(self, models: List[Dict[str, Any]]) -> List[nx.DiGraph]:
        graphs = []
        for model in models:
            graph = self.build_graph(model)
            graphs.append(graph)
        return graphs

    def print_graph_summary(self, graph: nx.DiGraph) -> None:
        print(f"\nGraph Summary for: {graph.graph.get('model_id', 'unknown')}")
        print("-" * 50)
        print(f"Number of nodes: {graph.number_of_nodes()}")
        print(f"Number of edges: {graph.number_of_edges()}")

        print("\nNodes:")
        for node, attrs in graph.nodes(data=True):
            print(f"  {node}: {attrs}")

        print("\nEdges:")
        for u, v, attrs in graph.edges(data=True):
            print(f"  {u} -> {v}: {attrs}")