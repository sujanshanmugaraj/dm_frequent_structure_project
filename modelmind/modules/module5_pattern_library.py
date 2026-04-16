"""
Module 5: Cross-Domain Pattern Library
Data Mining Concepts:
  - Hierarchical Clustering (Agglomerative / AGNES)
  - Dimensionality Reduction (PCA, t-SNE)
  - Multi-level Mining
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform

FEATURE_COLS = [
    "n_nodes", "n_edges", "n_class", "n_assoc", "n_gen",
    "density", "avg_in_degree", "avg_out_degree",
    "inheritance_ratio", "association_ratio"
]

CLUSTER_NAMES = {
    0: "Simple Association Chains",
    1: "Rich Inheritance Trees",
    2: "Dense Relational Models",
    3: "Sparse Minimal Models",
    4: "Complex Multi-Domain Models",
    5: "Balanced Structural Models",
}


class HierarchicalClusterer:
    """Agglomerative clustering for pattern taxonomy"""

    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters
        self.model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward"
        )
        self.scaler = MinMaxScaler()
        self.linkage_matrix = None

    def fit_predict(self, features):
        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values

        if len(X) < self.n_clusters + 1:
            return list(range(len(X))), None

        X_scaled = self.scaler.fit_transform(X)

        # Hierarchical clustering
        labels = self.model.fit_predict(X_scaled)

        # Compute linkage matrix for dendrogram
        try:
            self.linkage_matrix = linkage(X_scaled, method="ward")
        except:
            self.linkage_matrix = None

        # Compute within-cluster distances (cohesion)
        cluster_stats = {}
        for cl in range(self.n_clusters):
            idx = np.where(labels == cl)[0]
            if len(idx) > 1:
                X_cl = X_scaled[idx]
                dists = pdist(X_cl)
                avg_dist = float(np.mean(dists))
            else:
                avg_dist = 0.0
            cluster_stats[int(cl)] = {
                "size": int(sum(labels == cl)),
                "cohesion": round(1 - min(avg_dist, 1), 3),
                "name": CLUSTER_NAMES.get(cl, f"Cluster {cl}")
            }

        return labels.tolist(), cluster_stats

    def get_linkage_data(self):
        return self.linkage_matrix


class DimensionalityReducer:
    """PCA and t-SNE for 2D visualization of model space"""

    def __init__(self):
        self.pca = PCA(n_components=2, random_state=42)
        self.scaler = MinMaxScaler()

    def reduce_pca(self, features):
        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values

        if len(X) < 3:
            return [{"x": float(i), "y": 0.0} for i in range(len(X))], [0, 0]

        X_scaled = self.scaler.fit_transform(X)
        X_2d = self.pca.fit_transform(X_scaled)

        explained = self.pca.explained_variance_ratio_.tolist()
        points = [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)}
                  for p in X_2d]
        return points, explained

    def reduce_tsne(self, features):
        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values

        if len(X) < 5:
            return [{"x": float(i), "y": 0.0} for i in range(len(X))]

        X_scaled = self.scaler.fit_transform(X)
        perp = min(5, len(X) - 1)
        tsne = TSNE(n_components=2, random_state=42, perplexity=perp, max_iter=300)
        X_2d = tsne.fit_transform(X_scaled)

        return [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)}
                for p in X_2d]


class MultiLevelMiner:
    """Mine patterns at different granularity levels"""

    LEVELS = {
        "coarse":  ["n_class", "n_gen"],            # just classes & inheritance
        "medium":  ["n_class", "n_assoc", "n_gen"],  # + associations
        "fine":    FEATURE_COLS                       # all features
    }

    def mine(self, features, metadata):
        results = {}
        for level, cols in self.LEVELS.items():
            df = pd.DataFrame(features)
            avail = [c for c in cols if c in df.columns]
            X = df[avail].fillna(0)

            # At each level, find dominant structural profile
            means = X.mean().to_dict()
            dominant = max(means, key=means.get) if means else "unknown"
            results[level] = {
                "features_used": avail,
                "dominant_feature": dominant,
                "profile": {k: round(v, 3) for k, v in means.items()},
                "n_features": len(avail)
            }

        return results


class PatternLibrary:
    """Searchable catalog of discovered patterns"""

    def __init__(self):
        self.catalog = []

    def build(self, patterns, metadata, cluster_labels):
        domain_counts = {}
        for m in metadata:
            d = m.get("domain", "unknown")
            domain_counts[d] = domain_counts.get(d, 0) + 1

        for i, p in enumerate(patterns[:50]):  # top 50
            cl = cluster_labels[i % len(cluster_labels)] if cluster_labels else 0
            self.catalog.append({
                "id":          i,
                "pattern_id":  p.get("pattern_id", f"P{i}"),
                "description": p.get("description", ""),
                "support":     p.get("support", 0),
                "node_count":  p.get("node_count", 0),
                "cluster":     int(cl),
                "cluster_name": CLUSTER_NAMES.get(int(cl), f"Cluster {cl}"),
                "domains":     list(domain_counts.keys())[:3],
            })
        return self.catalog

    def search(self, query="", cluster=None, min_support=0):
        results = self.catalog
        if query:
            results = [p for p in results
                       if query.lower() in p["description"].lower()]
        if cluster is not None:
            results = [p for p in results if p["cluster"] == cluster]
        if min_support > 0:
            results = [p for p in results if p["support"] >= min_support]
        return results


def run_pattern_library(features, metadata, patterns):
    print("📚 Building Pattern Library...")

    # Hierarchical clustering
    hc = HierarchicalClusterer(n_clusters=min(4, max(2, len(features)//4)))
    labels, cluster_stats = hc.fit_predict(features)
    print(f"  Hierarchical clustering: {len(set(labels))} clusters")

    # Dimensionality reduction
    dr = DimensionalityReducer()
    pca_points, pca_explained = dr.reduce_pca(features)
    tsne_points = dr.reduce_tsne(features)
    print(f"  PCA explains {round(sum(pca_explained)*100,1)}% variance")

    # Multi-level mining
    mlm = MultiLevelMiner()
    multilevel = mlm.mine(features, metadata)
    print(f"  Multi-level mining: {len(multilevel)} levels")

    # Build pattern library
    lib = PatternLibrary()
    catalog = lib.build(patterns, metadata, labels)
    print(f"  Pattern library: {len(catalog)} entries")

    # Attach cluster labels to metadata
    enriched_metadata = []
    for i, m in enumerate(metadata):
        em = dict(m)
        em["cluster"] = int(labels[i]) if i < len(labels) else 0
        em["cluster_name"] = CLUSTER_NAMES.get(em["cluster"], "Unknown")
        em["pca_x"] = pca_points[i]["x"] if i < len(pca_points) else 0
        em["pca_y"] = pca_points[i]["y"] if i < len(pca_points) else 0
        em["tsne_x"] = tsne_points[i]["x"] if i < len(tsne_points) else 0
        em["tsne_y"] = tsne_points[i]["y"] if i < len(tsne_points) else 0
        enriched_metadata.append(em)

    return {
        "cluster_labels": labels,
        "cluster_stats": cluster_stats,
        "pca_points": pca_points,
        "pca_explained": pca_explained,
        "tsne_points": tsne_points,
        "multilevel_mining": multilevel,
        "pattern_catalog": catalog,
        "enriched_metadata": enriched_metadata,
        "pattern_library": lib,
        "linkage_matrix": hc.get_linkage_data()
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from modules.module1_pattern_discovery import run_pattern_discovery
    r1 = run_pattern_discovery()
    r5 = run_pattern_library(r1["features"], r1["metadata"], r1["patterns"])
    print(f"\nCluster stats: {r5['cluster_stats']}")
    print(f"PCA explained variance: {[round(v*100,1) for v in r5['pca_explained']]}%")
