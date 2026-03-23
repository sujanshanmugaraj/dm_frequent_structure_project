from typing import List, Dict, Any


class GSpanPatternParser:
    def __init__(self):
        self.node_label_decode = {
            1: "Class",
            2: "Association",
            3: "Generalization"
        }

        self.edge_label_decode = {
            1: "source",
            2: "target",
            3: "child",
            4: "parent"
        }

    def parse_patterns(self, file_path: str) -> List[Dict[str, Any]]:
        patterns = []

        current_pattern = None

        with open(file_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()

                if not line:
                    continue

                if line.startswith("-----------------"):
                    continue

                if line.startswith("Read:") or line.startswith("Mine:") or line.startswith("Total:"):
                    continue

                if line.startswith("t #"):
                    if current_pattern is not None:
                        patterns.append(current_pattern)

                    pattern_id = int(line.split("#")[1].strip())
                    current_pattern = {
                        "pattern_id": pattern_id,
                        "vertices": [],
                        "edges": [],
                        "support": None
                    }

                elif line.startswith("v ") and current_pattern is not None:
                    parts = line.split()
                    vertex_id = int(parts[1])
                    label_id = int(parts[2])

                    current_pattern["vertices"].append({
                        "vertex_id": vertex_id,
                        "label_id": label_id,
                        "label_name": self.node_label_decode.get(label_id, f"Unknown({label_id})")
                    })

                elif line.startswith("e ") and current_pattern is not None:
                    parts = line.split()
                    source = int(parts[1])
                    target = int(parts[2])
                    label_id = int(parts[3])

                    current_pattern["edges"].append({
                        "source": source,
                        "target": target,
                        "label_id": label_id,
                        "label_name": self.edge_label_decode.get(label_id, f"Unknown({label_id})")
                    })

                elif line.startswith("Support:") and current_pattern is not None:
                    support = int(line.split(":")[1].strip())
                    current_pattern["support"] = support

        if current_pattern is not None:
            patterns.append(current_pattern)

        return patterns

    def print_pattern_summary(self, patterns: List[Dict[str, Any]], top_k: int = 10) -> None:
        print("\nParsed Pattern Summary")
        print("=" * 60)

        for pattern in patterns[:top_k]:
            print(f"\nPattern ID : {pattern['pattern_id']}")
            print(f"Support    : {pattern['support']}")
            print(f"Vertices   : {len(pattern['vertices'])}")
            print(f"Edges      : {len(pattern['edges'])}")

            print("Nodes:")
            for v in pattern["vertices"]:
                print(f"  {v['vertex_id']} -> {v['label_name']}")

            print("Edges:")
            for e in pattern["edges"]:
                print(f"  {e['source']} -> {e['target']} ({e['label_name']})")

            print("-" * 60)

    def rank_patterns(self, patterns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(
            patterns,
            key=lambda p: (
                p["support"] if p["support"] is not None else -1,
                len(p["vertices"]),
                len(p["edges"])
            ),
            reverse=True
        )