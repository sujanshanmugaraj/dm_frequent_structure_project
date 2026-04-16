"""
known_pattern_matcher.py
Defines a library of known/expected UML structural patterns and tags each
mined pattern as 'known' or 'novel', matching the pattern-removal logic in
the parent CM-Mining repository (utils/patterns.py + main.py kpatterns).

Known pattern library (UML conceptual model domain):
  P1  – Simple Association      : Class → Assoc → Class (2 classes, 1 assoc, src+tgt edges)
  P2  – Self-Association        : Class → Assoc → same Class
  P3  – Simple Inheritance      : Class → Gen → Class (parent / child edges)
  P4  – Multi Subclass          : 1 parent Class + Gen + 2+ child Classes
  P5  – Association Chain       : Class → Assoc → Class → Assoc → Class
  P6  – Shared Association Hub  : 1 Assoc with 2+ source Classes
  P7  – Diamond Generalization  : 1 Class inherits from 2 Classes via 2 Gens
  P8  – Gen + Association       : Class that both inherits and associates
"""

import csv
import os
from typing import List, Dict, Any, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Pattern fingerprint helpers
# ──────────────────────────────────────────────────────────────────────────────

def _counts(pattern: Dict[str, Any]) -> Dict[str, int]:
    """Return counts of each node type and edge type in the pattern."""
    c: Dict[str, int] = {
        "Class": 0, "Association": 0, "Generalization": 0,
        "source": 0, "target": 0, "child": 0, "parent": 0,
    }
    for v in pattern.get("vertices", []):
        lbl = v.get("label_name", "")
        if lbl in c:
            c[lbl] += 1
    for e in pattern.get("edges", []):
        lbl = e.get("label_name", "")
        if lbl in c:
            c[lbl] += 1
    return c


# ──────────────────────────────────────────────────────────────────────────────
# Individual pattern matching predicates
# ──────────────────────────────────────────────────────────────────────────────

def _is_simple_association(c: Dict[str, int]) -> bool:
    """P1 – exactly 2 Class, 1 Association, 1 source edge, 1 target edge."""
    return (c["Class"] == 2 and c["Association"] == 1
            and c["source"] == 1 and c["target"] == 1
            and c["Generalization"] == 0)


def _is_self_association(pattern: Dict[str, Any], c: Dict[str, int]) -> bool:
    """P2 – association whose source and target point to the same class node."""
    if not (c["Class"] == 1 and c["Association"] == 1):
        return False
    edges = pattern.get("edges", [])
    src   = {e["source"] for e in edges if e.get("label_name") == "source"}
    tgt   = {e["target"] for e in edges if e.get("label_name") == "target"}
    return bool(src & tgt)  # same class node appears on both sides


def _is_simple_inheritance(c: Dict[str, int]) -> bool:
    """P3 – exactly 2 Class, 1 Generalization, 1 child edge, 1 parent edge."""
    return (c["Class"] == 2 and c["Generalization"] == 1
            and c["child"] == 1 and c["parent"] == 1
            and c["Association"] == 0)


def _is_multi_subclass(c: Dict[str, int]) -> bool:
    """P4 – 1+ parent Class, 2+ Gen nodes, 2+ child Classes."""
    return (c["Class"] >= 3 and c["Generalization"] >= 2
            and c["child"] >= 2 and c["parent"] >= 2
            and c["Association"] == 0)


def _is_association_chain(c: Dict[str, int]) -> bool:
    """P5 – 3 Classes, 2 Associations, 2 sources, 2 targets (linear chain)."""
    return (c["Class"] == 3 and c["Association"] == 2
            and c["source"] == 2 and c["target"] == 2
            and c["Generalization"] == 0)


def _is_shared_hub(c: Dict[str, int]) -> bool:
    """P6 – 1 Association with 2+ source Classes (star input)."""
    return (c["Association"] == 1 and c["Class"] >= 3
            and c["source"] >= 2 and c["target"] >= 1
            and c["Generalization"] == 0)


def _is_diamond_gen(c: Dict[str, int]) -> bool:
    """P7 – 3 Classes, 2 Generalizations, 2 child + 2 parent edges."""
    return (c["Class"] == 3 and c["Generalization"] == 2
            and c["child"] == 2 and c["parent"] == 2)


def _is_gen_and_assoc(c: Dict[str, int]) -> bool:
    """P8 – at least 1 Gen + 1 Association (mixed hierarchy + relation)."""
    return (c["Generalization"] >= 1 and c["Association"] >= 1
            and c["Class"] >= 2)


# ──────────────────────────────────────────────────────────────────────────────
# Lookup table in priority order
# ──────────────────────────────────────────────────────────────────────────────

KNOWN_PATTERNS: List[Tuple[str, Any]] = [
    ("P1_SimpleAssociation",   _is_simple_association),
    ("P2_SelfAssociation",     None),          # needs full pattern
    ("P3_SimpleInheritance",   _is_simple_inheritance),
    ("P4_MultiSubclass",       _is_multi_subclass),
    ("P5_AssociationChain",    _is_association_chain),
    ("P6_SharedHub",           _is_shared_hub),
    ("P7_DiamondGen",          _is_diamond_gen),
    ("P8_GenAndAssoc",         _is_gen_and_assoc),
]


# ──────────────────────────────────────────────────────────────────────────────
# Matcher class
# ──────────────────────────────────────────────────────────────────────────────

class KnownPatternMatcher:
    """
    Tags mined patterns as 'known' (matching a library structural template)
    or 'novel' (not matching any template).

    Mirrors the known-pattern detection logic in CM-Mining's main.py:
        pattern_graphs = utils.patterns.remove_graphs_from_list(pattern_graphs0, kpatterns)
    We keep all patterns but add a `known_pattern` field instead of removing.
    """

    def match_pattern(self, pattern: Dict[str, Any]) -> str:
        """
        Return the name of the first known pattern that matches,
        or 'novel' if none match.
        """
        c = _counts(pattern)
        for name, predicate in KNOWN_PATTERNS:
            if predicate is None:
                # self-association needs full pattern
                if name == "P2_SelfAssociation" and _is_self_association(pattern, c):
                    return name
            else:
                try:
                    if predicate(c):
                        return name
                except Exception:
                    pass
        return "novel"

    def tag_patterns(self, patterns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Add `known_pattern` field to every pattern.
        Returns the same list (modified in-place).
        """
        known_count = 0
        for p in patterns:
            tag = self.match_pattern(p)
            p["known_pattern"] = tag
            if tag != "novel":
                known_count += 1

        novel_count = len(patterns) - known_count
        print(
            f"[KnownPatternMatcher] {known_count} known  |  "
            f"{novel_count} novel  (out of {len(patterns)} patterns)"
        )
        return patterns

    def filter_novel_only(self, patterns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return only patterns tagged as 'novel'."""
        return [p for p in patterns if p.get("known_pattern", "novel") == "novel"]

    def filter_known_only(self, patterns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return only patterns matching a known template."""
        return [p for p in patterns if p.get("known_pattern", "novel") != "novel"]

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_csv(self, patterns: List[Dict[str, Any]], output_file: str) -> None:
        """Save pattern_id → known_pattern label as CSV."""
        if not patterns:
            return
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "pattern_id", "support", "vertices", "edges", "known_pattern"
            ])
            writer.writeheader()
            for p in patterns:
                writer.writerow({
                    "pattern_id":    p["pattern_id"],
                    "support":       p.get("support", ""),
                    "vertices":      len(p.get("vertices", [])),
                    "edges":         len(p.get("edges", [])),
                    "known_pattern": p.get("known_pattern", "novel"),
                })
        print(f"[KnownPatternMatcher] Known-pattern CSV saved to: {output_file}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def print_summary(self, patterns: List[Dict[str, Any]]) -> None:
        """Print a breakdown of known vs novel patterns."""
        from collections import Counter
        counts: Counter = Counter(p.get("known_pattern", "novel") for p in patterns)
        print("\nKnown Pattern Breakdown")
        print("=" * 50)
        total = len(patterns)
        for label, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            pct = 100 * cnt / total if total else 0
            bar = "█" * int(pct / 3)
            print(f"  {label:<26} {cnt:>5}  {pct:5.1f}%  {bar}")
        print(f"\n  Total: {total}")
