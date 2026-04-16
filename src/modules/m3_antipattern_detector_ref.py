"""
Module 3: Anti-Pattern Detector
Data Mining Concepts:
  - Classification (Decision Tree, Random Forest)
  - Imbalanced Learning (SMOTE oversampling)
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

FEATURE_COLS = [
    "n_nodes", "n_edges", "n_class", "n_assoc", "n_gen",
    "density", "avg_in_degree", "avg_out_degree",
    "max_in_degree", "max_out_degree", "has_cycle",
    "inheritance_ratio", "association_ratio"
]

ANTI_PATTERNS = {
    "cyclic_dependency": {
        "description": "Circular references between classes",
        "rule": lambda f: f.get("has_cycle", 0) == 1,
        "severity": "HIGH"
    },
    "god_class": {
        "description": "One class with too many associations",
        "rule": lambda f: f.get("max_out_degree", 0) > 6,
        "severity": "HIGH"
    },
    "sparse_model": {
        "description": "Model lacks sufficient structure",
        "rule": lambda f: f.get("n_nodes", 0) < 4 and f.get("n_edges", 0) < 3,
        "severity": "MEDIUM"
    },
    "no_inheritance": {
        "description": "Model has no generalization hierarchy",
        "rule": lambda f: f.get("n_gen", 0) == 0 and f.get("n_class", 0) > 5,
        "severity": "LOW"
    },
    "over_association": {
        "description": "Too many associations relative to classes",
        "rule": lambda f: f.get("association_ratio", 0) > 0.6,
        "severity": "MEDIUM"
    },
    "dense_graph": {
        "description": "Graph density too high, structural smell",
        "rule": lambda f: f.get("density", 0) > 0.5,
        "severity": "MEDIUM"
    }
}


class RuleBasedDetector:
    """Fast rule-based anti-pattern detection"""

    def detect(self, features):
        results = []
        for f in features:
            detected = []
            for name, ap in ANTI_PATTERNS.items():
                try:
                    if ap["rule"](f):
                        detected.append({
                            "pattern": name,
                            "description": ap["description"],
                            "severity": ap["severity"]
                        })
                except:
                    pass
            results.append({
                "anti_patterns": detected,
                "n_anti_patterns": len(detected),
                "has_anti_pattern": len(detected) > 0,
                "max_severity": max((d["severity"] for d in detected),
                                    key=lambda s: {"HIGH":3,"MEDIUM":2,"LOW":1}.get(s,0),
                                    default="NONE") if detected else "NONE"
            })
        return results


class MLClassifier:
    """ML-based classifier with SMOTE for imbalanced data"""

    def __init__(self):
        self.dt  = DecisionTreeClassifier(max_depth=5, random_state=42)
        self.rf  = RandomForestClassifier(n_estimators=50, random_state=42)
        self.le  = LabelEncoder()
        self.smote = SMOTE(random_state=42, k_neighbors=2)
        self.trained = False
        self.feature_importance = {}
        self.dt_rules = ""

    def prepare_data(self, features, metadata):
        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values
        y = np.array([1 if m.get("quality") == "bad" else 0 for m in metadata])
        return X, y, cols

    def train(self, features, metadata):
        X, y, cols = self.prepare_data(features, metadata)

        if len(X) < 6:
            print("  Not enough data to train classifier")
            return {}

        n_bad = sum(y)
        n_good = len(y) - n_bad
        print(f"  Class distribution: {n_good} good, {n_bad} bad")

        # Apply SMOTE if imbalanced
        if n_bad >= 2 and n_good >= 2 and n_bad != n_good:
            try:
                k = min(n_bad - 1, n_good - 1, 2)
                sm = SMOTE(random_state=42, k_neighbors=k)
                X_res, y_res = sm.fit_resample(X, y)
                print(f"  After SMOTE: {sum(y_res==0)} good, {sum(y_res==1)} bad")
            except Exception as e:
                print(f"  SMOTE skipped: {e}")
                X_res, y_res = X, y
        else:
            X_res, y_res = X, y

        # Train both models
        self.dt.fit(X_res, y_res)
        self.rf.fit(X_res, y_res)
        self.trained = True

        # Feature importance from RF
        self.feature_importance = dict(zip(cols, self.rf.feature_importances_))

        # Decision tree rules
        self.dt_rules = export_text(self.dt, feature_names=cols)

        # Cross-validation
        cv_results = {}
        if len(X_res) >= 6:
            try:
                cv = StratifiedKFold(n_splits=min(3, len(X_res)//2))
                dt_scores = cross_val_score(self.dt, X_res, y_res, cv=cv, scoring="f1_weighted")
                rf_scores = cross_val_score(self.rf, X_res, y_res, cv=cv, scoring="f1_weighted")
                cv_results = {
                    "dt_cv_f1": round(dt_scores.mean(), 3),
                    "rf_cv_f1": round(rf_scores.mean(), 3)
                }
            except Exception as e:
                cv_results = {"note": str(e)}

        return {
            "trained": True,
            "n_samples": len(X_res),
            "feature_importance": {k: round(v, 4)
                                   for k, v in sorted(self.feature_importance.items(),
                                                       key=lambda x: -x[1])},
            "dt_rules": self.dt_rules,
            "cv_results": cv_results
        }

    def predict(self, features):
        if not self.trained:
            return [{"predicted_bad": False, "confidence": 0.5}] * len(features)

        df = pd.DataFrame(features)
        cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[cols].fillna(0).values

        rf_proba = self.rf.predict_proba(X)
        dt_preds = self.dt.predict(X)

        results = []
        for i in range(len(X)):
            bad_prob = rf_proba[i][1] if rf_proba.shape[1] > 1 else 0.5
            results.append({
                "predicted_bad": bool(dt_preds[i] == 1),
                "confidence": round(float(bad_prob), 3),
                "risk_level": "HIGH" if bad_prob > 0.7 else "MEDIUM" if bad_prob > 0.4 else "LOW"
            })
        return results


def run_antipattern_detection(features, metadata):
    print("🚨 Running Anti-Pattern Detection...")

    # Rule-based detection
    rbd = RuleBasedDetector()
    rule_results = rbd.detect(features)
    n_detected = sum(1 for r in rule_results if r["has_anti_pattern"])
    print(f"  Rule-based: {n_detected}/{len(features)} models have anti-patterns")

    # ML classifier
    clf = MLClassifier()
    train_results = clf.train(features, metadata)
    ml_preds = clf.predict(features)
    n_risky = sum(1 for p in ml_preds if p["risk_level"] in ["HIGH", "MEDIUM"])
    print(f"  ML classifier: {n_risky} high/medium risk models")

    return {
        "rule_based": rule_results,
        "ml_predictions": ml_preds,
        "training_results": train_results,
        "n_antipattern_models": n_detected,
        "n_risky_models": n_risky,
        "anti_pattern_definitions": {
            k: {"description": v["description"], "severity": v["severity"]}
            for k, v in ANTI_PATTERNS.items()
        }
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from modules.module1_pattern_discovery import run_pattern_discovery
    result = run_pattern_discovery()
    ap = run_antipattern_detection(result["features"], result["metadata"])
    print(f"\nFeature importances:")
    for k, v in list(ap["training_results"].get("feature_importance", {}).items())[:5]:
        print(f"  {k}: {v}")
