"""Step 4 - fine-tune the chosen email model (config.BASE_EMAIL_MODEL).

Training uses data/email_train.csv; data/email_val.csv picks the best epoch
(config.FT_BEST_METRIC). The test split is never used here. Training runs on
the CPU (config.FT_USE_CPU) so that a second run gives the same model file.

    python finetune.py                # train, save to models/phishing-email-finetuned
    python finetune.py --push         # train, save and upload to the Hugging Face Hub
    python finetune.py --upload-only  # upload the saved folder (no retraining)
    python finetune.py --check-hub    # is the Hub copy the same file as the saved folder?
Uploading needs `hf auth login` first. The saved folder is uploaded as-is, so
the app downloads exactly the files that were evaluated.

Outputs: models/phishing-email-finetuned/, results/finetune_log.csv,
         results/finetune_validation.csv, results/finetuned_model_fingerprint.csv
"""
import argparse
import hashlib

import pandas as pd
from datasets import Dataset
from huggingface_hub import HfApi
from sklearn.metrics import accuracy_score, f1_score, recall_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

import config as C

ID2LABEL = {i: name for name, i in C.FINETUNED_LABELS.items()}


def load_split(split, tokenizer):
    """Read one CSV split and tokenize it (padding is done per batch by the collator)."""
    path = C.DATA_DIR / f"email_{split}.csv"
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(f"{path} is missing. Run prepare_data.py first (step 1).")
    ds = Dataset.from_pandas(df[["text", "label"]].astype({"text": str}))
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=C.EMAIL_MAX_TOKENS),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"accuracy": accuracy_score(labels, preds), "recall": recall_score(labels, preds),
            "f1": f1_score(labels, preds)}


def local_fingerprint():
    """SHA-256 of the saved weights file; two models are the same only if this matches."""
    digest = hashlib.sha256()
    with open(C.FINETUNED_DIR / C.WEIGHTS_FILE, "rb") as weights:
        for block in iter(lambda: weights.read(1 << 20), b""):   # 1 MB at a time
            digest.update(block)
    return digest.hexdigest()


def hub_fingerprint():
    """SHA-256 that the Hub stores for the uploaded weights file (None if not there)."""
    info = HfApi().model_info(C.FINETUNED_HUB_ID, files_metadata=True)
    for item in info.siblings:
        if item.rfilename == C.WEIGHTS_FILE and item.lfs:
            return item.lfs.sha256
    return None


def check_hub():
    """Say whether the app's model (Hub) is the file produced by this program."""
    try:
        local, hub = local_fingerprint(), hub_fingerprint()
    except Exception as err:          # no saved folder yet, or no network
        print(f"Could not compare the two copies ({err}).")
        return
    print(f"Saved folder : {local}\nHub copy     : {hub}")
    if local == hub:
        print("MATCH: the Streamlit app loads exactly the model saved by finetune.py.")
    else:
        print("DIFFERENT: upload the saved folder with `python finetune.py --upload-only`.")


def save_run_summary(trainer):
    """Save the training log, the validation scores per epoch and the model fingerprint."""
    log = pd.DataFrame(trainer.state.log_history)
    log.to_csv(C.RESULTS_DIR / "finetune_log.csv", index=False)

    wanted = ["epoch", "eval_loss", "eval_accuracy", "eval_recall", "eval_f1"]
    per_epoch = log.dropna(subset=["eval_loss"])[wanted].drop_duplicates("epoch")
    kept = trainer.state.best_model_checkpoint or ""
    per_epoch["kept"] = [kept.endswith(f"checkpoint-{step}")
                         for step in log.dropna(subset=["eval_loss"]).drop_duplicates("epoch")["step"]]
    per_epoch.to_csv(C.RESULTS_DIR / "finetune_validation.csv", index=False)
    print("\nValidation scores per epoch (kept = the epoch that was saved):")
    print(per_epoch.round(4).to_string(index=False))

    fingerprint = pd.DataFrame([{
        "weights_file": C.WEIGHTS_FILE, "sha256": local_fingerprint(),
        "device": str(trainer.model.device), "seed": C.SEED,
        "train_minutes": round(float(log["train_runtime"].dropna().iloc[0]) / 60, 1)}])
    fingerprint.to_csv(C.RESULTS_DIR / "finetuned_model_fingerprint.csv", index=False)
    print(f"\nModel fingerprint (SHA-256): {fingerprint.loc[0, 'sha256']}")


def model_card():
    """Hub README; every number is read from the result files (needs evaluate_finetuned.py)."""
    rows = pd.read_csv(C.RESULTS_DIR / "dataset_summary.csv").query("dataset == 'email'").set_index("stage")["rows"]
    cols = ["version", "accuracy", "precision", "recall", "f1", "false_positive_rate",
            "missed_phishing", "false_alarms", "accuracy_classic", "accuracy_modern"]
    results = pd.read_csv(C.RESULTS_DIR / "pretrained_vs_finetuned.csv")[cols]
    table = "\n".join("| " + " | ".join(map(str, r)) + " |"
                      for r in [cols, ["---"] * len(cols), *results.itertuples(index=False)])
    base, data, modern = C.BASE_EMAIL_MODEL, C.EMAIL_DATASET[0], C.MODERN_EMAIL_DATASET[0]
    return f"""---
base_model: {base}
datasets: [{data}, {modern}]
language: [en]
pipeline_tag: text-classification
---
# Phishing email triage model (ISOM5160 course project)

Labels `legitimate` / `phishing`. Fine-tuned from [{base}](https://huggingface.co/{base})
for a Streamlit app that helps SOC analysts triage reported emails. Code: {C.GITHUB_URL}

- Training: {rows['train']:,} emails from [{data}](https://huggingface.co/datasets/{data})
  and [{modern}](https://huggingface.co/datasets/{modern}),
  {C.FT_EPOCHS} epochs, learning rate {C.FT_LEARNING_RATE}, batch size {C.FT_BATCH_SIZE},
  inputs truncated to {C.EMAIL_MAX_TOKENS} tokens; best epoch chosen by F1 on {rows['val']:,} validation emails.
- Test: {rows['test']:,} held-out emails that were not in the training data of any candidate model.
  The modern emails are LLM-generated, so their accuracy is likely optimistic.

{table}

Built for teaching; not for production use. Not affiliated with HSBC.
"""


def upload():
    """Upload the saved model folder and its model card to the Hub as a public model repo."""
    try:
        api = HfApi()
        api.create_repo(C.FINETUNED_HUB_ID, exist_ok=True)
        api.upload_folder(folder_path=C.FINETUNED_DIR, repo_id=C.FINETUNED_HUB_ID,
                          commit_message="Upload fine-tuned phishing email model")
        if (C.RESULTS_DIR / "pretrained_vs_finetuned.csv").exists():
            api.upload_file(path_or_fileobj=model_card().encode(), path_in_repo="README.md",
                            repo_id=C.FINETUNED_HUB_ID, commit_message="Add model card")
        print(f"Uploaded to https://huggingface.co/{C.FINETUNED_HUB_ID}")
    except Exception as err:          # most often: not logged in, or wrong user name
        print(f"Upload failed ({err}). Run `hf auth login`, then `python finetune.py --upload-only`.")


def train():
    if C.BASE_EMAIL_MODEL is None:
        raise SystemExit("Set BASE_EMAIL_MODEL in config.py first (step 3).")
    set_seed(C.SEED)

    base, revision = C.BASE_EMAIL_MODEL, C.EMAIL_CANDIDATES[C.BASE_EMAIL_MODEL]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, revision=revision, num_labels=2, id2label=ID2LABEL, label2id=C.FINETUNED_LABELS)

    training_args = TrainingArguments(
        output_dir=str(C.MODELS_DIR / "checkpoints"),
        num_train_epochs=C.FT_EPOCHS,
        learning_rate=C.FT_LEARNING_RATE,
        per_device_train_batch_size=C.FT_BATCH_SIZE,
        per_device_eval_batch_size=C.BATCH_SIZE,
        weight_decay=C.FT_WEIGHT_DECAY,
        warmup_ratio=C.FT_WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=C.FT_BEST_METRIC,
        logging_steps=C.FT_LOGGING_STEPS,
        seed=C.SEED,
        use_cpu=C.FT_USE_CPU,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args,
                      train_dataset=load_split("train", tokenizer),
                      eval_dataset=load_split("val", tokenizer),
                      data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=compute_metrics)
    trainer.train()
    print("Best validation scores:", trainer.evaluate())

    trainer.save_model(C.FINETUNED_DIR)
    tokenizer.save_pretrained(C.FINETUNED_DIR)
    print(f"Saved fine-tuned model to {C.FINETUNED_DIR}")
    save_run_summary(trainer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="train, then upload to the Hub")
    parser.add_argument("--upload-only", action="store_true", help="upload the saved model only")
    parser.add_argument("--check-hub", action="store_true",
                        help="compare the saved model with the Hub copy (no retraining)")
    args = parser.parse_args()
    if args.check_hub:
        check_hub()
        return
    if not args.upload_only:
        train()
    if args.push or args.upload_only:
        upload()
        check_hub()


if __name__ == "__main__":
    main()
