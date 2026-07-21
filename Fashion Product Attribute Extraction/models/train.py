"""
Trains a multi-output attribute-extraction model over product descriptions.

Pipeline: TF-IDF (word + char n-grams) -> MultiOutputClassifier(LogisticRegression)
One classifier head per attribute (category, silhouette, fabric, neckline, sleeve,
length, embellishment, color), sharing a single text vectorizer.

Outputs:
  - models/product_attribute_model.pkl  (fitted sklearn Pipeline)
  - models/label_encoders.pkl           (per-attribute LabelEncoder)
  - models/evaluation_report.json       (per-attribute accuracy/F1 + overall F1)
  - models/evaluation_report.md         (human-readable version incl. failure cases)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

ATTRS = ["category", "silhouette", "fabric", "neckline", "sleeve", "length", "embellishment", "color"]
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "product_attributes_dataset.csv")
MODEL_DIR = os.path.dirname(__file__)


def main():
    df = pd.read_csv(DATA_PATH)
    X = df["description"]
    y_raw = df[ATTRS].copy()

    encoders = {}
    y = pd.DataFrame(index=y_raw.index)
    for col in ATTRS:
        le = LabelEncoder()
        y[col] = le.fit_transform(y_raw[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )),
        ("clf", MultiOutputClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        )),
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    report = {"per_attribute": {}, "failure_examples": {}}
    macro_f1s = []

    for i, col in enumerate(ATTRS):
        y_true_col = y_test[col].values
        y_pred_col = predictions[:, i]

        acc = accuracy_score(y_true_col, y_pred_col)
        f1_macro = f1_score(y_true_col, y_pred_col, average="macro", zero_division=0)
        macro_f1s.append(f1_macro)

        report["per_attribute"][col] = {
            "accuracy": round(float(acc), 4),
            "f1_macro": round(float(f1_macro), 4),
        }

        # collect up to 3 misclassified examples per attribute for the failure report
        mis_idx = np.where(y_true_col != y_pred_col)[0]
        examples = []
        le = encoders[col]
        for j in mis_idx[:3]:
            test_row_idx = y_test.index[j]
            examples.append({
                "description": df.loc[test_row_idx, "description"],
                "true": le.inverse_transform([y_true_col[j]])[0],
                "predicted": le.inverse_transform([y_pred_col[j]])[0],
            })
        report["failure_examples"][col] = examples

    overall_f1 = float(np.mean(macro_f1s))
    overall_acc = float(np.mean([report["per_attribute"][c]["accuracy"] for c in ATTRS]))
    report["overall"] = {
        "average_accuracy": round(overall_acc, 4),
        "average_macro_f1": round(overall_f1, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "product_attribute_model.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))

    with open(os.path.join(MODEL_DIR, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    write_markdown_report(report, os.path.join(MODEL_DIR, "evaluation_report.md"))

    print(json.dumps(report["overall"], indent=2))
    for col in ATTRS:
        print(f"{col:15s} acc={report['per_attribute'][col]['accuracy']:.3f}  "
              f"f1_macro={report['per_attribute'][col]['f1_macro']:.3f}")


def write_markdown_report(report, path):
    lines = ["# Evaluation Report\n"]
    o = report["overall"]
    lines.append(f"- Train / test split: {o['n_train']} / {o['n_test']} examples")
    lines.append(f"- **Overall average accuracy:** {o['average_accuracy']}")
    lines.append(f"- **Overall average macro-F1:** {o['average_macro_f1']}\n")

    lines.append("## Per-attribute metrics\n")
    lines.append("| Attribute | Accuracy | Macro F1 |")
    lines.append("|---|---|---|")
    for col, m in report["per_attribute"].items():
        lines.append(f"| {col} | {m['accuracy']} | {m['f1_macro']} |")

    lines.append("\n## Common failure cases\n")
    any_failures = False
    for col, examples in report["failure_examples"].items():
        if not examples:
            continue
        any_failures = True
        lines.append(f"**{col}**")
        for ex in examples:
            lines.append(f"- `{ex['description']}` → predicted `{ex['predicted']}`, actual `{ex['true']}`")
        lines.append("")
    if not any_failures:
        lines.append("No misclassifications on the held-out test set at this dataset size.")

    lines.append("\n## Known limitations (small synthetic dataset)\n")
    lines.append(
        "- Descriptions are template-generated, so the model leans on a small set of "
        "surface phrasings rather than deep semantic understanding; free-form real-world "
        "copy (marketing language, typos, mixed attribute order) will be harder.\n"
        "- Rare label values with few training examples get lower recall — the classic "
        "long-tail problem for any attribute with many possible values (e.g. `fabric`).\n"
        "- Attributes not explicitly stated in a description (e.g. no color mentioned) "
        "cannot be inferred and will default to whatever the classifier's prior favors.\n"
        "- Synonym drift (e.g. 'tea length' vs 'calf length', 'crew neck' vs 'round neck') "
        "will be misclassified unless normalized in preprocessing or added to training data.\n"
    )

    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
