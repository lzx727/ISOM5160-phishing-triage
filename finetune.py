"""Step 4 - fine-tune the chosen email model (config.BASE_EMAIL_MODEL).

Training uses data/email_train.csv; data/email_val.csv picks the best epoch
(F1). The test split is never used here. A GPU (CUDA or Apple MPS) is used
automatically when present; on Colab run `!python finetune.py`.

    python finetune.py                # train, save to models/phishing-email-finetuned
    python finetune.py --push         # train, save and upload to the Hugging Face Hub
    python finetune.py --upload-only  # upload the saved folder (no retraining)
Uploading needs `hf auth login` first. The saved folder is uploaded as-is, so
the app downloads exactly the files that were evaluated.

Outputs: models/phishing-email-finetuned/, results/finetune_log.csv
"""
import argparse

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
    df = pd.read_csv(C.DATA_DIR / f"email_{split}.csv")
    ds = Dataset.from_pandas(df[["text", "label"]].astype({"text": str}))
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=C.EMAIL_MAX_TOKENS),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"accuracy": accuracy_score(labels, preds), "recall": recall_score(labels, preds),
            "f1": f1_score(labels, preds)}


def model_card():
    """Hub README; every number is read from the result files (needs evaluate_finetuned.py)."""
    rows = pd.read_csv(C.RESULTS_DIR / "dataset_summary.csv").query("dataset == 'email'").set_index("stage")["rows"]
    cols = ["version", "accuracy", "precision", "recall", "f1", "false_positive_rate",
            "missed_phishing", "false_alarms"]
    results = pd.read_csv(C.RESULTS_DIR / "pretrained_vs_finetuned.csv")[cols]
    table = "\n".join("| " + " | ".join(map(str, r)) + " |"
                      for r in [cols, ["---"] * len(cols), *results.itertuples(index=False)])
    base, data = C.BASE_EMAIL_MODEL, C.EMAIL_DATASET[0]
    return f"""---
base_model: {base}
datasets: [{data}]
language: [en]
pipeline_tag: text-classification
---
# Phishing email triage model (ISOM5160 course project)

Labels `legitimate` / `phishing`. Fine-tuned from [{base}](https://huggingface.co/{base})
for a Streamlit app that helps SOC analysts triage reported emails. Code: {C.GITHUB_URL}

- Training: {rows['train']:,} emails from [{data}](https://huggingface.co/datasets/{data}),
  {C.FT_EPOCHS} epochs, learning rate {C.FT_LEARNING_RATE}, batch size {C.FT_BATCH_SIZE},
  inputs truncated to {C.EMAIL_MAX_TOKENS} tokens; best epoch chosen by F1 on {rows['val']:,} validation emails.
- Test: {rows['test']:,} held-out emails that were not in the training data of any candidate model.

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
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        seed=C.SEED,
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
    pd.DataFrame(trainer.state.log_history).to_csv(C.RESULTS_DIR / "finetune_log.csv", index=False)
    print(f"Saved fine-tuned model to {C.FINETUNED_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="train, then upload to the Hub")
    parser.add_argument("--upload-only", action="store_true", help="upload the saved model only")
    args = parser.parse_args()
    if not args.upload_only:
        train()
    if args.push or args.upload_only:
        upload()


if __name__ == "__main__":
    main()
