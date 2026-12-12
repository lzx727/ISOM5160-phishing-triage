"""Shared settings for every script and the Streamlit app.

All model IDs, label maps, paths and thresholds live here, so the experiments,
the fine-tuning run and the deployed app always use the same values.
"""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # downloaded source files (not in git)
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# ---------------------------------------------------------------- datasets
# (repo id, pinned commit, files, [text column, label column]). Pinning the
# commit keeps every split identical when the graders re-run prepare_data.py.
EMAIL_DATASET = ("zefang-liu/phishing-email-dataset", "34085a032c123ca237f314a01a67909cdea35e34",
                 ["Phishing_Email.csv"], ["Email Text", "Email Type"])
EMAIL_LABELS = {"Safe Email": 0, "Phishing Email": 1}
# Second email source. The first one is mostly spam from the 2000s (pills, loans,
# lottery) against Enron and mailing-list mail, so a model trained on it alone
# passes today's workplace lures (password expiry, shared file, fake invoice).
# This set holds recent-style phishing and legitimate business emails written
# by an LLM; it is already labelled 0 = legitimate, 1 = phishing.
MODERN_EMAIL_DATASET = ("Dizzzy0x00/LLMGen-Phishing-Email-Dataset", "d717e5457b71cb44dd038dafe6a81cea5e0badab",
                        ["GPT_Phishing_Email_dataset.csv"], ["content", "label"])
MODERN_TEST_SHARE = 0.20    # share of the unseen modern emails held out for testing
CLASSIC, MODERN = "classic", "modern"   # values of the "source" column in the email splits
URL_DATASET = ("kmack/Phishing_urls", "ef1558ba51b6b3e1a2c264ec8227be0a08736e10",
               ["data/test-00000-of-00001-4d6cbda5297196e7.parquet"], ["text", "label"])  # 1 = phishing
VAL_SHARE = 0.10        # share of the non-test emails kept for validation
URL_TEST_SIZE = 1000    # URLs sampled for the Pipeline 2 test set

# ------------------------------------------------- candidate models (pinned)
# "labels" maps each raw pipeline label to 1 (phishing / malicious) or 0 (safe).
# A dict gives O(1) look-up per prediction and lets models with different label
# names share one scoring function (see triage.phishing_scores).
EMAIL_CANDIDATES = {
    "cybersectony/phishing-email-detection-distilbert_v2.4.1": {
        "revision": "6724dec17360ab1f6450553f1d950404f66a5dde",
        # 4 classes: legit email, phishing email, legit URL, phishing URL
        "labels": {"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 0, "LABEL_3": 1}},
    "aamoshdahal/email-phishing-distilbert-finetuned": {
        "revision": "f9d211125fcb6e85cf73630957667bc2a6e93ed3",
        "labels": {"LABEL_0": 0, "LABEL_1": 1}},
    "mshenoda/roberta-spam": {
        "revision": "d0544d2a88175d3f3d3f73acff55d2adf0b9bd58",
        "labels": {"LABEL_0": 0, "LABEL_1": 1}},
}
URL_CANDIDATES = {
    "CrabInHoney/urlbert-tiny-v4-phishing-classifier": {
        "revision": "fd962a5cd04e20ceed46aa8a6e31a2b40d4c8916",
        "labels": {"LABEL_0": 0, "LABEL_1": 1}},
    "kmack/malicious-url-detection": {
        "revision": "258499831602e1aea6c1f00e8483b820dd14b391",
        "labels": {"BENIGN": 0, "MALWARE": 1}},
    "imanoop7/bert-phishing-detector": {
        "revision": "a4a930727975c8a41d9c1ff40e46968ae33e11d9",
        "labels": {"Safe": 0, "Not Safe": 1}},
}

# Public training data of every screened model, used for the leakage check:
# model -> (pipeline, (repo id, pinned commit, files, [text column])).
# aamoshdahal was trained on a Kaggle copy of these corpora; the Hub dataset
# below is the closest public proxy (Enron, Ling, CEAS, SpamAssassin, TREC).
TRAINING_DATA = {
    "cybersectony/phishing-email-detection-distilbert_v2.4.1": ("email", (
        "cybersectony/PhishingEmailDetectionv2.0", "afba38f4a7ffbe89259ab68ae7c6426f944496cc",
        ["data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"], ["content"])),
    "aamoshdahal/email-phishing-distilbert-finetuned": ("email", (
        "puyang2025/seven-phishing-email-datasets", "b7f3f8d99ebd4fd0af0a5afe027420e53f08d1a4",
        ["train.parquet"], ["text"])),
    "mshenoda/roberta-spam": ("email", (
        "mshenoda/spam-messages", "1a15c873c18e04dca75e2a109778e5ddf85d6a50",
        ["spam_messages_train.csv", "spam_messages_val.csv", "spam_messages_test.csv"], ["text"])),
    # screened but excluded (see results/leakage_screening.csv)
    "ealvaradob/bert-finetuned-phishing": ("email", (
        "ealvaradob/phishing-dataset", "55caf9af01ae498d68ff44886ff69a4b165eb54b",
        ["texts.json"], ["text"])),
    "mrm8488/bert-tiny-finetuned-enron-spam-detection": ("email", (
        "SetFit/enron_spam", "1916f66c89d52221ae33eb57d44498b4f3a5df22",
        ["train.jsonl", "test.jsonl"], ["text"])),
    "CrabInHoney/urlbert-tiny-v4-phishing-classifier": ("url", (
        "ealvaradob/phishing-dataset", "55caf9af01ae498d68ff44886ff69a4b165eb54b",
        ["urls.json"], ["text"])),
    "kmack/malicious-url-detection": ("url", (
        "kmack/Phishing_urls", "ef1558ba51b6b3e1a2c264ec8227be0a08736e10",
        ["data/train-00000-of-00001-d8afc95a165ea87b.parquet"], ["text"])),
    "imanoop7/bert-phishing-detector": ("url", (
        "imanoop7/phishing_url_classification", "0118cd4920124470ef743e17317c8a2e40cd5689",
        ["phishing_dataset.csv"], ["text"])),
}

# ------------------------------------------------------------- inference
EMAIL_MAX_TOKENS = 256      # long emails are truncated; keeps CPU inference fast
URL_MAX_TOKENS = 64
BATCH_SIZE = 32
PHISHING_THRESHOLD = 0.50   # score >= threshold -> phishing / high-risk URL

# ------------------------------------------------------------ fine-tuning
BASE_EMAIL_MODEL = "aamoshdahal/email-phishing-distilbert-finetuned"   # chosen in step 3
FT_EPOCHS = 2
FT_LEARNING_RATE = 2e-5
FT_BATCH_SIZE = 16
FT_WEIGHT_DECAY = 0.01
FT_WARMUP_RATIO = 0.10      # share of steps with a rising learning rate
FT_LOGGING_STEPS = 50
FT_BEST_METRIC = "f1"       # validation metric that decides which epoch is kept
# Train on the CPU even when a GPU is present. GPU maths (CUDA, Apple MPS) gives
# slightly different weights on each machine, so a GPU run cannot be repeated
# exactly. With the CPU and SEED fixed, two runs on one computer give the same
# model file (checked through the SHA-256 written to results/finetuned_model_fingerprint.csv).
FT_USE_CPU = True
WEIGHTS_FILE = "model.safetensors"   # the file whose SHA-256 identifies a fine-tuned model
FINETUNED_DIR = MODELS_DIR / "phishing-email-finetuned"
FINETUNED_HUB_ID = "lzx727/isom5160-phishing-email-triage"   # Hugging Face repo
FINETUNED_LABELS = {"legitimate": 0, "phishing": 1}
GITHUB_URL = "https://github.com/lzx727/ISOM5160-phishing-triage"   # code repo (model card, workbook)
APP_URL = "https://isom5160-phishing-triage.streamlit.app"          # deployed app (workbook)

# ------------------------------------------------------------------- app
APP_URL_MODEL = "kmack/malicious-url-detection"                         # chosen in step 3
MAX_EMAIL_CHARS = 20_000    # input validation limit
MAX_URLS = 20               # URLs scored per email (protects the free CPU)
