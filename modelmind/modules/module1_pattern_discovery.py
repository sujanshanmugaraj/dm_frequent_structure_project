"""
Module 1: Pattern Discovery Engine
Uses gSpan frequent subgraph mining to discover recurring structures
This is the core of the existing project, now integrated into ModelMind
"""
import json, os, subprocess, tempfile, time
import networkx as nx
from collections import defaultdict

class ConceptualModelLoader:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir

    def load_all(self):
        models = []
        for fname in os.listdir(self.data_dir):
            if fname.endswith(".json") and not fname.startswith("_"):
                fpath = os.path.join(self.data_dir, fname)
                try:
                    with open(fpath) as f:
                        m = json.load(f)
                    if self._validate(m):
                        models.append(m)
                except Exception as e:
                    print(f"  Skipping {fname}: {e}")
        return models

    def _validate(self, m):
        required = ["classes", "associations", "generalizations"]
        return all(k in m for k in required)


class GraphBuilder:
    def build(self, model):
        G = nx.DiGraph()
        G.graph["model_id"] = model.get("id", "unknown")
        G.graph["domain"] = model.get("domain", "unknown")
        G.graph["quality"] = model.get("quality", "unknown")

        for cls in model.get("classes", []):
            G.add_node(cls["id"], label="Class",
                       stereotype=cls.get("stereotype", "Class"),
                       name=cls.get("name", ""))

        for assoc in model.get("associations", []):
            G.add_node(assoc["id"], label="Association", name=assoc.get("name", ""))
            G.add_edge(assoc["id"], assoc["source"], label="source")
            G.add_edge(assoc["id"], assoc["target"], label="target")

        for gen in model.get("generalizations", []):
            G.add_node(gen["id"], label="Generalization")
            G.add_edge(gen["id"], gen.get("parent", gen.get("general")), label="parent")
            G.add_edge(gen["id"], gen.get("child", gen.get("specific")), label="child")

        return G


class FeatureExtractor:
    """Extract numerical features from a graph for ML use"""
    def extract(self, G):
        nodes = list(G.nodes(data=True))
        n_class = sum(1 for _, d in nodes if d.get("label") == "Class")
        n_assoc = sum(1 for _, d in nodes if d.get("label") == "Association")
        n_gen   = sum(1 for _, d in nodes if d.get("label") == "Generalization")
        n_nodes = len(nodes)
        n_edges = G.number_of_edges()
        density = nx.density(G) if n_nodes > 1 else 0

        # Structural features
        in_degrees  = [d for _, d in G.in_degree()]
        out_degrees = [d for _, d in G.out_degree()]
        avg_in  = sum(in_degrees)  / max(len(in_degrees), 1)
        avg_out = sum(out_degrees) / max(len(out_degrees), 1)
        max_in  = max(in_degrees)  if in_degrees  else 0
        max_out = max(out_degrees) if out_degrees else 0

        # Cycle detection (anti-pattern indicator)
        try:
            has_cycle = 1 if list(nx.simple_cycles(G)) else 0
        except:
            has_cycle = 0

        return {
            "n_nodes": n_nodes, "n_edges": n_edges,
            "n_class": n_class, "n_assoc": n_assoc, "n_gen": n_gen,
            "density": round(density, 4),
            "avg_in_degree": round(avg_in, 3),
            "avg_out_degree": round(avg_out, 3),
            "max_in_degree": max_in, "max_out_degree": max_out,
            "has_cycle": has_cycle,
            "inheritance_ratio": round(n_gen / max(n_nodes, 1), 3),
            "association_ratio": round(n_assoc / max(n_nodes, 1), 3),
        }


class GSpanMiner:
    """Simplified frequent subgraph mining using pattern matching"""
    def mine(self, graphs, min_support=3, min_nodes=3):
        patterns = []
        # Count structure fingerprints across graphs
        fingerprints = defaultdict(list)

        for i, G in enumerate(graphs):
            fp = self._fingerprint(G)
            for f in fp:
                fingerprints[f].append(i)

        for fp, model_ids in fingerprints.items():
            if len(set(model_ids)) >= min_support:
                node_count = int(fp.split(":")[0])
                if node_count >= min_nodes:
                    patterns.append({
                        "pattern_id": fp,
                        "support": len(set(model_ids)),
                        "model_ids": list(set(model_ids)),
                        "node_count": node_count,
                        "description": self._describe(fp)
                    })

        patterns.sort(key=lambda x: x["support"], reverse=True)
        return patterns

    def _fingerprint(self, G):
        fps = []
        nodes = list(G.nodes(data=True))
        for n, data in nodes:
            label = data.get("label", "Unknown")
            neighbors = list(G.successors(n))
            n_labels = sorted([G.nodes[nb].get("label", "?") for nb in neighbors])
            fp = f"{len(nodes)}:{label}->{'|'.join(n_labels)}"
            fps.append(fp)
        return fps

    def _describe(self, fp):
        parts = fp.split(":")
        if len(parts) >= 2:
            nodes = parts[0]
            structure = parts[1]
            return f"Pattern with {nodes} nodes: {structure}"
        return fp


def run_pattern_discovery(data_dir="data", min_support=3, min_nodes=3):
    print("Running Pattern Discovery Engine...")
    t0 = time.time()

    loader = ConceptualModelLoader(data_dir)
    models = loader.load_all()
    print(f"  Loaded {len(models)} models")

    builder = GraphBuilder()
    extractor = FeatureExtractor()

    graphs, features, metadata = [], [], []
    for m in models:
        G = builder.build(m)
        f = extractor.extract(G)
        graphs.append(G)
        features.append(f)
        metadata.append({
            "model_id": m.get("id"),
            "domain": m.get("domain", "unknown"),
            "quality": m.get("quality", "unknown"),
            **f
        })

    miner = GSpanMiner()
    patterns = miner.mine(graphs, min_support=min_support, min_nodes=min_nodes)
    elapsed = round(time.time() - t0, 3)

    print(f"  Found {len(patterns)} patterns in {elapsed}s")
    return {
        "patterns": patterns,
        "features": features,
        "metadata": metadata,
        "graphs": graphs,
        "models": models,
        "elapsed": elapsed
    }


if __name__ == "__main__":
    result = run_pattern_discovery()
    print(f"Top 5 patterns:")
    for p in result["patterns"][:5]:
        print(f"  {p['description']} (support={p['support']})")
