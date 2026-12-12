"""Step 2 - compare three candidate models per pipeline on the held-out test sets.

Every candidate scores the same test set on CPU, because Streamlit Community
Cloud is CPU-only. Metrics come from the confusion matrix since the two error
types cost the SOC differently: a missed phishing email (false negative) can
lead to a breach, a false alarm (false positive) wastes analyst time.

Output: results/model_comparison.csv
"""
import platform
import time

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

import config as C
from triage import load_classifier, phishing_scores


def source_scores(labels, preds, sources):
    """Accuracy and phishing recall for each email source (classic, modern)."""
    table = pd.DataFrame({"label": labels, "pred": preds, "source": sources})
    scores = {}
    for source, rows in table.groupby("source"):
        phishing = rows[rows["label"] == 1]
        scores[f"accuracy_{source}"] = round((rows["label"] == rows["pred"]).mean(), 4)
        scores[f"recall_{source}"] = round((phishing["pred"] == 1).mean(), 4)
    return scores


def evaluate_model(model_id, revision, label_map, texts, labels, max_tokens, sources=None):
    """Score one model on a test set -> dict of accuracy, error and speed metrics.

    sources (optional) names where each sample comes from; when given, accuracy
    and recall are also reported per source.
    """
    clf = load_classifier(model_id, revision)
    lengths = [len(ids) for ids in clf.tokenizer(texts)["input_ids"]]
    phishing_scores(clf, texts[:C.BATCH_SIZE], label_map, max_tokens)   # warm-up, not timed
    start = time.perf_counter()
    scores = phishing_scores(clf, texts, label_map, max_tokens)
    runtime = time.perf_counter() - start

    preds = [int(s >= C.PHISHING_THRESHOLD) for s in scores]
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    by_source = source_scores(labels, preds, sources) if sources is not None else {}
    return {
        "model": model_id,
        "params_millions": round(sum(p.numel() for p in clf.model.parameters()) / 1e6, 1),
        "test_samples": len(labels),
        "accuracy": round((tp + tn) / len(labels), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "false_positive_rate": round(fp / (fp + tn), 4),
        "missed_phishing": int(fn),
        "false_alarms": int(fp),
        "runtime_seconds": round(runtime, 1),
        "ms_per_sample": round(1000 * runtime / len(labels), 1),
        "share_truncated": round(sum(n > max_tokens for n in lengths) / len(lengths), 4),
        **by_source,
    }


def main():
    tests = {
        "Pipeline 1 - email": (C.EMAIL_CANDIDATES, pd.read_csv(C.DATA_DIR / "email_test.csv"), C.EMAIL_MAX_TOKENS),
        "Pipeline 2 - URL": (C.URL_CANDIDATES, pd.read_csv(C.DATA_DIR / "url_test.csv"), C.URL_MAX_TOKENS),
    }
    print(f"Hardware: {platform.processor() or platform.machine()}, CPU threads = {torch.get_num_threads()}")
    rows = []
    for pipeline_name, (candidates, test, max_tokens) in tests.items():
        for model_id, spec in candidates.items():          # systematic loop over candidates
            print(f"{pipeline_name}: evaluating {model_id} on {len(test)} samples ...")
            try:
                row = evaluate_model(model_id, spec["revision"], spec["labels"],
                                     test["text"].astype(str).tolist(), test["label"].tolist(), max_tokens,
                                     sources=test.get("source"))     # None for the URL test set
            except Exception as err:                      # e.g. network error: report, keep going
                print(f"  ! skipped {model_id}: {err}")
                continue
            rows.append({"pipeline": pipeline_name, **row})

    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS_DIR / "model_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.drop(columns=["pipeline"]).to_string(index=False))


if __name__ == "__main__":
    main()
