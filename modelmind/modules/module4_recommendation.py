"""
Module 4: AI Recommendation Engine
Data Mining Concepts:
  - Sequential Pattern Mining (PrefixSpan-style)
  - Similarity Search (Cosine, Jaccard)
  - Collaborative Filtering (item-based)
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict, Counter

FEATURE_COLS = [
    "n_nodes", "n_edges", "n_class", "n_assoc", "n_gen",
    "density", "avg_in_degree", "avg_out_degree",
    "inheritance_ratio", "association_ratio"
]

DOMAIN_PATTERNS = {
    "hospital":   ["use_generalization", "add_associations", "add_cardinality"],
    "banking":    ["add_inheritance_tree", "use_aggregation", "add_security_classes"],
    "ecommerce":  ["use_composition", "add_state_classes", "avoid_cycles"],
    "university": ["use_generalization", "add_role_classes", "use_association_class"],
    "library":    ["add_catalog_pattern", "use_generalization", "add_member_roles"],
}

PATTERN_SUGGESTIONS = {
    "use_generalization":      "Add a generalization hierarchy — group similar classes under a parent",
    "add_associations":        "Connect isolated classes with meaningful associations",
    "add_inheritance_tree":    "Create an inheritance tree for entity types",
    "use_aggregation":         "Use aggregation to model whole-part relationships",
    "add_security_classes":    "Add authentication and authorization classes",
    "use_composition":         "Use composition for tightly coupled sub-components",
    "add_state_classes":       "Model lifecycle states as separate classes or enums",
    "avoid_cycles":            "Remove circular dependencies — they cause maintenance issues",
    "add_role_classes":        "Model actor roles as specialized classes",
    "use_association_class":   "Use association classes to capture relationship attributes",
    "add_catalog_pattern":     "Implement a Catalog/Index pattern for searchable entities",
    "add_cardinality":         "Specify cardinalities on all associations",
    "add_member_roles":        "Define member role specializations explicitly",
    "add_more_classes":        "Model is too small — add more domain classes",
    "reduce_density":          "Graph density is high — consider splitting large classes",
    "add_generalization":      "No inheritance found — consider if any classes share properties",
}


class SequentialPatternMiner:
    """Mine sequences of construct usage across models"""

    def mine(self, metadata, min_support=3):
        # Build sequences: per domain, what constructs appear together
        domain_sequences = defaultdict(list)
        for m in metadata:
            domain = m.get("domain", "unknown")
            seq = []
            if m.get("n_gen", 0) > 0:       seq.append("has_inheritance")
            if m.get("n_assoc", 0) > 3:     seq.append("rich_associations")
            if m.get("n_class", 0) > 6:     seq.append("large_class_set")
            if m.get("has_cycle", 0):       seq.append("cyclic_structure")
            if m.get("density", 0) > 0.3:   seq.append("dense_graph")
            if m.get("quality") == "good":   seq.append("high_quality")
            else:                            seq.append("low_quality")
            domain_sequences[domain].append(seq)

        # Count frequent pairs
        pair_counts = Counter()
        for domain, seqs in domain_sequences.items():
            for seq in seqs:
                for i in range(len(seq)):
                    for j in range(i+1, len(seq)):
                        pair_counts[(seq[i], seq[j])] += 1

        sequential_patterns = []
        for (a, b), count in pair_counts.most_common(20):
            if count >= min_support:
                sequential_patterns.append({
                    "sequence": [a, b],
                    "support": count,
                    "insight": f"Models with '{a}' often also have '{b}'"
                })

        return sequential_patterns


class SimilaritySearcher:
    """Find similar models using cosine similarity"""

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.X_scaled = None
        self.metadata = None

    def fit(self, features, metadata):
        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values
        self.X_scaled = self.scaler.fit_transform(X)
        self.metadata = metadata
        self.cols = cols
        return self

    def find_similar(self, query_features, top_k=3):
        if self.X_scaled is None or len(self.X_scaled) == 0:
            return []

        df_q = pd.DataFrame([query_features])
        cols = [c for c in self.cols if c in df_q.columns]
        q_vec = df_q[cols].fillna(0).values
        q_scaled = self.scaler.transform(q_vec)

        sims = cosine_similarity(q_scaled, self.X_scaled)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in top_idx:
            m = self.metadata[idx]
            results.append({
                "model_id":   m.get("model_id", str(idx)),
                "domain":     m.get("domain", "unknown"),
                "quality":    m.get("quality", "unknown"),
                "similarity": round(float(sims[idx]), 3)
            })
        return results


class CollaborativeFilteringRecommender:
    """Recommend patterns based on similar domain models"""

    def __init__(self):
        self.domain_pattern_matrix = None

    def fit(self, metadata):
        # Build domain x pattern matrix from known good models
        domains = list(set(m.get("domain","unknown") for m in metadata))
        patterns = list(DOMAIN_PATTERNS.keys())

        matrix = pd.DataFrame(0.0, index=domains, columns=patterns)
        for m in metadata:
            d = m.get("domain","unknown")
            if m.get("quality") == "good" and d in DOMAIN_PATTERNS:
                for p in DOMAIN_PATTERNS[d]:
                    if p in matrix.columns:
                        matrix.loc[d, p] += 1

        # Normalize
        row_max = matrix.max(axis=1).replace(0, 1)
        self.domain_pattern_matrix = matrix.div(row_max, axis=0)
        return self

    def recommend(self, query_features, domain, top_k=5):
        suggestions = []

        # Rule-based recommendations from features
        if query_features.get("has_cycle", 0):
            suggestions.append("avoid_cycles")
        if query_features.get("n_gen", 0) == 0 and query_features.get("n_class",0) > 4:
            suggestions.append("add_generalization")
        if query_features.get("n_nodes", 0) < 5:
            suggestions.append("add_more_classes")
        if query_features.get("density", 0) > 0.5:
            suggestions.append("reduce_density")

        # Collaborative filtering from domain
        if self.domain_pattern_matrix is not None and domain in self.domain_pattern_matrix.index:
            scores = self.domain_pattern_matrix.loc[domain]
            top = scores.nlargest(top_k).index.tolist()
            for p in top:
                if p not in suggestions:
                    suggestions.append(p)

        # Domain-specific patterns
        if domain in DOMAIN_PATTERNS:
            for p in DOMAIN_PATTERNS[domain]:
                if p not in suggestions:
                    suggestions.append(p)

        # Return top_k with descriptions
        results = []
        for s in suggestions[:top_k]:
            if s in PATTERN_SUGGESTIONS:
                results.append({
                    "pattern": s,
                    "suggestion": PATTERN_SUGGESTIONS[s],
                    "priority": "HIGH" if s in ["avoid_cycles","add_generalization"]
                                else "MEDIUM"
                })
        return results


def run_recommendations(features, metadata, quality_scores):
    print("💡 Running Recommendation Engine...")

    # Sequential pattern mining
    spm = SequentialPatternMiner()
    seq_patterns = spm.mine(metadata, min_support=2)
    print(f"  Found {len(seq_patterns)} sequential patterns")

    # Similarity search
    searcher = SimilaritySearcher()
    searcher.fit(features, metadata)

    # Collaborative filtering
    cf = CollaborativeFilteringRecommender()
    cf.fit(metadata)

    # Per-model recommendations
    recommendations = []
    for i, (f, m) in enumerate(zip(features, metadata)):
        domain = m.get("domain", "unknown")
        similar = searcher.find_similar(f, top_k=3)
        recs = cf.recommend(f, domain, top_k=5)
        qs = quality_scores[i] if i < len(quality_scores) else {"score": 50, "grade": "C"}

        recommendations.append({
            "model_id":    m.get("model_id", str(i)),
            "domain":      domain,
            "quality_score": qs.get("score", 50),
            "similar_models": similar,
            "recommendations": recs,
            "priority_action": recs[0]["suggestion"] if recs else "Model looks good!"
        })

    print(f"  Generated recommendations for {len(recommendations)} models")
    return {
        "sequential_patterns": seq_patterns,
        "recommendations": recommendations,
        "similarity_searcher": searcher,
        "cf_recommender": cf
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from modules.module1_pattern_discovery import run_pattern_discovery
    from modules.module2_quality_scorer import run_quality_analysis
    r1 = run_pattern_discovery()
    r2 = run_quality_analysis(r1["metadata"], r1["features"])
    r4 = run_recommendations(r1["features"], r1["metadata"], r2["quality_scores"])
    print(f"\nSequential patterns found: {len(r4['sequential_patterns'])}")
    print(f"Sample recommendation: {r4['recommendations'][0]['priority_action']}")
