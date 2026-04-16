"""
uml_renderer.py
Renders mined gSpan patterns and original graphs as proper UML-style diagrams,
matching the back2UML + UMLviz modules from the parent CM-Mining repository.

Node type → visual style mapping:
  Class          → rectangle, blue fill
  Association    → diamond, orange fill
  Generalization → inverted triangle (hollow), green fill

Edge style:
  source / target  → solid directed arrow
  child            → dashed arrow (→ generalization node)
  parent           → hollow triangle arrowhead (inheritance)
"""

import os
import math
from typing import Dict, Any, List, Optional

import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


# ──────────────────────────────────────────────────────────────────────────────
# Colour / style constants
# ──────────────────────────────────────────────────────────────────────────────
NODE_STYLES: Dict[str, Dict] = {
    "Class": {
        "facecolor": "#4a6fa5",   # steel blue
        "edgecolor": "#2c4a7c",
        "textcolor": "white",
        "shape": "rect",
    },
    "Association": {
        "facecolor": "#e07b3a",   # burnt orange
        "edgecolor": "#b05a20",
        "textcolor": "white",
        "shape": "diamond",
    },
    "Generalization": {
        "facecolor": "#3aab6a",   # green
        "edgecolor": "#1f7a48",
        "textcolor": "white",
        "shape": "triangle",
    },
}

DEFAULT_STYLE = {
    "facecolor": "#888888",
    "edgecolor": "#555555",
    "textcolor": "white",
    "shape": "rect",
}

EDGE_STYLES: Dict[str, Dict] = {
    "source":  {"color": "#e07b3a", "style": "-",  "arrowstyle": "->", "lw": 1.5},
    "target":  {"color": "#4a6fa5", "style": "-",  "arrowstyle": "->", "lw": 1.5},
    "child":   {"color": "#3aab6a", "style": "--", "arrowstyle": "->", "lw": 1.2},
    "parent":  {"color": "#3aab6a", "style": "-",  "arrowstyle": "-|>","lw": 1.5},
}

BG_COLOR  = "#0e0e1a"
AX_COLOR  = "#1a1a2e"
TEXT_COLOR = "#e0e0ff"


# ──────────────────────────────────────────────────────────────────────────────
# Layout helper: hierarchical + spring fallback
# ──────────────────────────────────────────────────────────────────────────────

def _layout(G: nx.DiGraph) -> Dict:
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
        return pos
    except Exception:
        pass
    try:
        pos = nx.bfs_layout(G, start=list(G.nodes())[0])
        return pos
    except Exception:
        pass
    return nx.spring_layout(G, seed=42, k=2.5)


# ──────────────────────────────────────────────────────────────────────────────
# Node drawing helpers
# ──────────────────────────────────────────────────────────────────────────────

def _draw_rect(ax, cx, cy, label, style, w=0.35, h=0.18):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02",
        facecolor=style["facecolor"],
        edgecolor=style["edgecolor"],
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=7.5, fontweight="bold",
            color=style["textcolor"], zorder=4, wrap=True)


def _draw_diamond(ax, cx, cy, label, style, hw=0.28, hh=0.15):
    xs = [cx,      cx + hw, cx,      cx - hw, cx]
    ys = [cy + hh, cy,      cy - hh, cy,      cy + hh]
    ax.fill(xs, ys, color=style["facecolor"], zorder=3)
    ax.plot(xs, ys, color=style["edgecolor"], lw=1.5, zorder=3)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=6.5, fontweight="bold",
            color=style["textcolor"], zorder=4)


def _draw_triangle(ax, cx, cy, label, style, hw=0.26, hh=0.18):
    xs = [cx,      cx + hw, cx - hw, cx]
    ys = [cy + hh, cy - hh, cy - hh, cy + hh]
    ax.fill(xs, ys, color=style["facecolor"], zorder=3)
    ax.plot(xs, ys, color=style["edgecolor"], lw=1.5, zorder=3)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=6.5, fontweight="bold",
            color=style["textcolor"], zorder=4)


def _draw_node(ax, cx, cy, label, node_type):
    style = NODE_STYLES.get(node_type, DEFAULT_STYLE)
    shape = style["shape"]
    if shape == "rect":
        _draw_rect(ax, cx, cy, label, style)
    elif shape == "diamond":
        _draw_diamond(ax, cx, cy, label, style)
    elif shape == "triangle":
        _draw_triangle(ax, cx, cy, label, style)


# ──────────────────────────────────────────────────────────────────────────────
# Edge drawing helper
# ──────────────────────────────────────────────────────────────────────────────

def _draw_edge(ax, x1, y1, x2, y2, edge_label, offset=0.04):
    es = EDGE_STYLES.get(edge_label, {"color": "#888888", "style": "-",
                                       "arrowstyle": "->", "lw": 1.2})
    # slight perpendicular offset so bidirectional edges don't overlap
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1e-9
    ox, oy = -dy / length * offset, dx / length * offset

    ax.annotate(
        "",
        xy=(x2 + ox, y2 + oy),
        xytext=(x1 + ox, y1 + oy),
        arrowprops=dict(
            arrowstyle=es["arrowstyle"],
            color=es["color"],
            lw=es["lw"],
            linestyle=es["style"],
            connectionstyle="arc3,rad=0.08",
        ),
        zorder=2,
    )

    mx = (x1 + x2) / 2 + ox * 1.5
    my = (y1 + y2) / 2 + oy * 1.5
    ax.text(mx, my, edge_label, fontsize=6, color="#c0b8ff",
            ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.1", fc="#1a1a2e", ec="none", alpha=0.7))


# ──────────────────────────────────────────────────────────────────────────────
# Main renderer class
# ──────────────────────────────────────────────────────────────────────────────

class UMLRenderer:
    """
    Renders patterns and original graphs as UML-style diagrams.
    Replaces the plain NetworkX spring-layout visualiser with proper
    typed node shapes (box / diamond / triangle) matching the parent
    CM-Mining tool's visual output.
    """

    def __init__(self, dpi: int = 150, figsize=(8, 5)):
        self.dpi = dpi
        self.figsize = figsize

    # ------------------------------------------------------------------
    # Pattern → NetworkX graph
    # ------------------------------------------------------------------

    @staticmethod
    def pattern_to_nx(pattern: Dict[str, Any]) -> nx.DiGraph:
        G = nx.DiGraph()
        for v in pattern.get("vertices", []):
            G.add_node(v["vertex_id"],
                       label=v["label_name"],
                       node_type=v["label_name"])
        for e in pattern.get("edges", []):
            G.add_edge(e["source"], e["target"], label=e["label_name"])
        return G

    # ------------------------------------------------------------------
    # Draw a single pattern
    # ------------------------------------------------------------------

    def draw_pattern(
        self,
        pattern: Dict[str, Any],
        output_path: Optional[str] = None,
        show: bool = False,
        ax: Optional[plt.Axes] = None,
    ) -> None:
        G = self.pattern_to_nx(pattern)
        own_fig = ax is None
        if own_fig:
            fig, ax = plt.subplots(figsize=self.figsize)
            fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(AX_COLOR)

        if G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "Empty pattern", transform=ax.transAxes,
                    ha="center", va="center", color=TEXT_COLOR)
        else:
            pos = _layout(G)

            # Normalise positions to [0,1]×[0,1]
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            xr = (xmax - xmin) or 1.0
            yr = (ymax - ymin) or 1.0

            norm_pos = {
                node: (0.1 + 0.8 * (p[0] - xmin) / xr,
                       0.1 + 0.8 * (p[1] - ymin) / yr)
                for node, p in pos.items()
            }

            # Draw edges first (below nodes)
            for u, v, data in G.edges(data=True):
                x1, y1 = norm_pos[u]
                x2, y2 = norm_pos[v]
                _draw_edge(ax, x1, y1, x2, y2, data.get("label", ""))

            # Draw nodes
            for node, data in G.nodes(data=True):
                cx, cy = norm_pos[node]
                _draw_node(ax, cx, cy, data.get("label", str(node)),
                           data.get("node_type", "Class"))

        # Title
        sup = pattern.get("support", "?")
        nv  = len(pattern.get("vertices", []))
        ne  = len(pattern.get("edges", []))
        sim_cl = pattern.get("sim_cluster", "")
        cl_str = f" | sim-cluster {sim_cl}" if sim_cl != "" else ""
        title = (f"Pattern #{pattern['pattern_id']}  |  support={sup}  |  "
                 f"{nv}v {ne}e{cl_str}")
        ax.set_title(title, color="#a78bfa", fontsize=8, pad=6)
        ax.axis("off")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)

        # Legend
        legend_items = [
            mpatches.Patch(color=NODE_STYLES["Class"]["facecolor"], label="Class"),
            mpatches.Patch(color=NODE_STYLES["Association"]["facecolor"], label="Association"),
            mpatches.Patch(color=NODE_STYLES["Generalization"]["facecolor"], label="Generalization"),
        ]
        ax.legend(handles=legend_items, loc="lower right", fontsize=6,
                  facecolor="#1a1a2e", labelcolor=TEXT_COLOR, framealpha=0.8)

        if own_fig:
            plt.tight_layout()
            if output_path:
                os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight",
                            facecolor=BG_COLOR)
            if show:
                plt.show()
            plt.close()

    # ------------------------------------------------------------------
    # Draw top-K patterns (saves to output_dir/pattern_<id>.png)
    # ------------------------------------------------------------------

    def render_top_k(
        self,
        patterns: List[Dict[str, Any]],
        output_dir: str,
        top_k: int = 5,
    ) -> List[str]:
        os.makedirs(output_dir, exist_ok=True)
        saved = []
        for pattern in patterns[:top_k]:
            fname = (
                f"uml_pattern_{pattern['pattern_id']}"
                f"_sup{pattern.get('support', 0)}"
                f"_v{len(pattern.get('vertices', []))}.png"
            )
            path = os.path.join(output_dir, fname)
            self.draw_pattern(pattern, output_path=path, show=False)
            saved.append(path)
        print(f"[UMLRenderer] Saved {len(saved)} UML pattern diagrams to: {output_dir}")
        return saved

    # ------------------------------------------------------------------
    # Draw original graph (model graph) in UML style
    # ------------------------------------------------------------------

    def draw_model_graph(
        self,
        graph: nx.DiGraph,
        output_path: Optional[str] = None,
        show: bool = False,
    ) -> None:
        own_fig = True
        fig, ax = plt.subplots(figsize=self.figsize)
        fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(AX_COLOR)

        if graph.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "Empty graph", transform=ax.transAxes,
                    ha="center", va="center", color=TEXT_COLOR)
        else:
            pos = _layout(graph)
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            xr = (xmax - xmin) or 1.0
            yr = (ymax - ymin) or 1.0
            norm_pos = {
                n: (0.1 + 0.8 * (p[0] - xmin) / xr,
                    0.1 + 0.8 * (p[1] - ymin) / yr)
                for n, p in pos.items()
            }

            for u, v, data in graph.edges(data=True):
                x1, y1 = norm_pos[u]
                x2, y2 = norm_pos[v]
                _draw_edge(ax, x1, y1, x2, y2, data.get("label", ""))

            for node, data in graph.nodes(data=True):
                cx, cy = norm_pos[node]
                name = data.get("name", str(node))
                node_type = data.get("node_type", "Class")
                label_line = f"{data.get('label','')}\n{name}" if name else str(node)
                _draw_node(ax, cx, cy, label_line, node_type)

        model_id = graph.graph.get("model_id", "unknown")
        ax.set_title(f"Model: {model_id}", color="#a78bfa", fontsize=9, pad=8)
        ax.axis("off")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)

        legend_items = [
            mpatches.Patch(color=NODE_STYLES["Class"]["facecolor"], label="Class"),
            mpatches.Patch(color=NODE_STYLES["Association"]["facecolor"], label="Association"),
            mpatches.Patch(color=NODE_STYLES["Generalization"]["facecolor"], label="Generalization"),
        ]
        ax.legend(handles=legend_items, loc="lower right", fontsize=6,
                  facecolor="#1a1a2e", labelcolor=TEXT_COLOR, framealpha=0.8)

        plt.tight_layout()
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight",
                        facecolor=BG_COLOR)
        if show:
            plt.show()
        plt.close()
