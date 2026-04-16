"""
Module 2: Model Quality Scorer
Data Mining Concepts:
  - Association Rule Mining (Apriori / FP-Growth via mlxtend)
  - Anomaly / Outlier Detection (Isolation Forest, LOF)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


FEATURE_COLS = [
    "n_nodes", "n_edges", "n_class", "n_assoc", "n_gen",
    "density", "avg_in_degree", "avg_out_degree",
    "max_in_degree", "max_out_degree", "has_cycle",
    "inheritance_ratio", "association_ratio"
]

QUALITY_WEIGHTS = {
    "n_nodes":           0.10,
    "n_edges":           0.08,
    "n_class":           0.10,
    "n_assoc":           0.08,
    "n_gen":             0.07,
    "density":          -0.05,   # high density = bad
    "avg_in_degree":    -0.05,
    "avg_out_degree":   -0.05,
    "has_cycle":        -0.25,   # cycles are anti-patterns
    "inheritance_ratio": 0.12,
    "association_ratio": 0.10,
}


class AssociationRuleMiner:
    """Mine rules like: IF has_cycle THEN low quality"""

    def mine(self, metadata, min_support=0.3, min_confidence=0.6):
        # Discretize features into boolean transactions
        transactions = []
        for m in metadata:
            items = []
            items.append(f"quality={m.get('quality','unknown')}")
            items.append(f"cycle={'yes' if m.get('has_cycle',0) else 'no'}")
            items.append(f"size={'large' if m.get('n_nodes',0)>10 else 'small'}")
            items.append(f"gen_rich={'yes' if m.get('inheritance_ratio',0)>0.2 else 'no'}")
            items.append(f"assoc_rich={'yes' if m.get('association_ratio',0)>0.2 else 'no'}")
            items.append(f"dense={'yes' if m.get('density',0)>0.3 else 'no'}")
            domain = m.get("domain","unknown")
            items.append(f"domain={domain}")
            transactions.append(items)

        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)
        df = pd.DataFrame(te_array, columns=te.columns_)

        try:
            freq_items = apriori(df, min_support=min_support, use_colnames=True)
            if len(freq_items) == 0:
                return [], []
            rules = association_rules(freq_items, metric="confidence",
                                      min_threshold=min_confidence)
            rules_list = []
            for _, row in rules.iterrows():
                rules_list.append({
                    "antecedent": list(row["antecedents"]),
                    "consequent": list(row["consequents"]),
                    "support":    round(row["support"], 3),
                    "confidence": round(row["confidence"], 3),
                    "lift":       round(row["lift"], 3)
                })
            return freq_items.to_dict("records"), rules_list
        except Exception as e:
            print(f"  Association mining warning: {e}")
            return [], []


class AnomalyDetector:
    """Detect structurally unusual models"""

    def __init__(self):
        self.iso_forest = IsolationForest(contamination=0.15, random_state=42)
        self.lof = LocalOutlierFactor(n_neighbors=5, contamination=0.15)
        self.scaler = MinMaxScaler()

    def fit_predict(self, features):
        df = pd.DataFrame(features)
        # Keep only numeric cols present
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values

        if len(X) < 4:
            return [{"anomaly_if": False, "anomaly_lof": False, "score": 0.5}] * len(X)

        X_scaled = self.scaler.fit_transform(X)

        if_preds  = self.iso_forest.fit_predict(X_scaled)   # -1 = anomaly
        lof_preds = self.lof.fit_predict(X_scaled)          # -1 = anomaly
        if_scores = self.iso_forest.decision_function(X_scaled)

        results = []
        for i in range(len(X)):
            norm_score = float(np.clip((if_scores[i] + 0.5), 0, 1))
            results.append({
                "anomaly_if":  bool(if_preds[i] == -1),
                "anomaly_lof": bool(lof_preds[i] == -1),
                "anomaly_score": round(1 - norm_score, 3),  # higher = more anomalous
                "is_anomaly":  bool(if_preds[i] == -1 and lof_preds[i] == -1)
            })
        return results


class QualityScorer:
    """Score each model 0-100"""

    def score(self, features):
        scores = []
        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0)

        # Normalize
        scaler = MinMaxScaler()
        X_norm = pd.DataFrame(scaler.fit_transform(X), columns=cols)

        for i, row in X_norm.iterrows():
            raw = features[i]
            score = 50  # base

            # Penalize cycles heavily
            if raw.get("has_cycle", 0):
                score -= 25

            # Reward good structure
            score += min(raw.get("n_class", 0) * 2, 15)
            score += min(raw.get("n_gen", 0) * 3, 15)
            score += min(raw.get("n_assoc", 0) * 1.5, 10)

            # Penalize extreme density
            density = raw.get("density", 0)
            if density > 0.5:
                score -= 10
            elif density < 0.05 and raw.get("n_nodes", 0) > 3:
                score -= 5

            score = max(0, min(100, score))
            grade = "A" if score>=85 else "B" if score>=70 else "C" if score>=55 else "D"
            scores.append({"score": round(score, 1), "grade": grade})

        return scores


def run_quality_analysis(metadata, features):
    print("📊 Running Quality Analysis...")

    # Association rules
    arm = AssociationRuleMiner()
    freq_items, rules = arm.mine(metadata, min_support=0.25, min_confidence=0.5)
    print(f"  Found {len(rules)} association rules")

    # Anomaly detection
    ad = AnomalyDetector()
    anomalies = ad.fit_predict(features)
    n_anomalies = sum(1 for a in anomalies if a["is_anomaly"])
    print(f"  Detected {n_anomalies} anomalous models")

    # Quality scores
    qs = QualityScorer()
    scores = qs.score(features)
    avg_score = round(sum(s["score"] for s in scores) / max(len(scores), 1), 1)
    print(f"  Average quality score: {avg_score}/100")

    return {
        "association_rules": rules,
        "frequent_items": freq_items,
        "anomaly_results": anomalies,
        "quality_scores": scores,
        "avg_quality_score": avg_score,
        "n_anomalies": n_anomalies
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from modules.module1_pattern_discovery import run_pattern_discovery
    result = run_pattern_discovery()
    qa = run_quality_analysis(result["metadata"], result["features"])
    print(f"\nTop 3 Association Rules:")
    for r in qa["association_rules"][:3]:
        print(f"  {r['antecedent']} => {r['consequent']} (conf={r['confidence']})")
