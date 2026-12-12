"""Step 5 - pretrained vs fine-tuned email model on the same held-out test set.

Both versions are scored in one run, on the same CPU, with the same code as
compare_models.py, so accuracy, error counts and runtime are comparable.
The fine-tuned model is read from models/ if present, otherwise from the Hub
(the copy the Streamlit app uses).

Output: results/pretrained_vs_finetuned.csv
"""
import pandas as pd

import config as C
from compare_models import evaluate_model
from triage import finetuned_source


def main():
    test = pd.read_csv(C.DATA_DIR / "email_test.csv")
    texts, labels = test["text"].astype(str).tolist(), test["label"].tolist()
    base = C.BASE_EMAIL_MODEL
    finetuned = finetuned_source()
    versions = [
        ("pretrained", base, C.EMAIL_CANDIDATES[base]["revision"], C.EMAIL_CANDIDATES[base]["labels"]),
        ("fine-tuned", finetuned, None, C.FINETUNED_LABELS),
    ]
    rows = []
    for version, model_id, revision, labels_map in versions:
        print(f"Evaluating {version} model: {model_id}")
        rows.append({"version": version, **evaluate_model(model_id, revision, labels_map, texts, labels,
                                                          C.EMAIL_MAX_TOKENS, sources=test["source"])})
    table = pd.DataFrame(rows)
    table.loc[table["version"] == "fine-tuned", "model"] = C.FINETUNED_HUB_ID   # report the public name
    table.to_csv(C.RESULTS_DIR / "pretrained_vs_finetuned.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
