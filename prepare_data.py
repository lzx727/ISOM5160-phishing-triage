"""Step 1 - download, clean and split the email and URL datasets.

Cleaning never edits a text; it only removes rows (counts are saved):
  * empty texts and texts that carry both labels,
  * exact duplicates, then near-duplicates (same first 300 letters/digits),
    so no email can sit in both the training and the test split.

Leakage-aware test sets: a candidate model must not be tested on samples it
was trained on. We compare our data with the public training data of every
screened model (results/leakage_screening.csv) and build each test set only
from samples that none of the three candidates has seen.

Two email sources are joined (column "source" in every email split):
  * classic - config.EMAIL_DATASET: every unseen row goes to the test split,
    the rows a candidate has seen are used for training and validation;
  * modern  - config.MODERN_EMAIL_DATASET: no candidate has seen these, so a
    stratified config.MODERN_TEST_SHARE is held out for testing and the rest
    joins training and validation.

Outputs: data/email_{train,val,test}.csv, data/url_test.csv,
         results/leakage_screening.csv, results/dataset_summary.csv
"""
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

import config as C

NEAR_DUP_CHARS = 300


def load_hub_table(repo, revision, files, columns):
    """Download pinned dataset files from the Hub (kept in data/raw) and stack them."""
    frames = []
    for name in files:
        path = hf_hub_download(repo, name, repo_type="dataset", revision=revision,
                               local_dir=C.RAW_DIR / repo.replace("/", "__"))
        suffix = Path(name).suffix
        if suffix == ".parquet":
            frames.append(pd.read_parquet(path, columns=columns))
        elif suffix == ".csv":
            frames.append(pd.read_csv(path, usecols=columns))
        else:  # .json / .jsonl
            frames.append(pd.read_json(path, lines=suffix == ".jsonl")[columns])
    return pd.concat(frames, ignore_index=True)


def email_keys(texts):
    """Exact key (case/spacing ignored) and near-duplicate key (letters+digits prefix)."""
    lower = texts.astype(str).str.lower()
    exact = lower.str.replace(r"\s+", " ", regex=True).str.strip()
    near = lower.str.replace(r"[^a-z0-9]", "", regex=True).str[:NEAR_DUP_CHARS]
    return exact, near


def url_key(urls):
    """Compare URLs without scheme, 'www.', case or a trailing slash."""
    return (urls.astype(str).str.strip().str.lower().str.rstrip("/")
            .str.replace(r"^[a-z]+://", "", regex=True).str.replace(r"^www\.", "", regex=True))


def clean(df, key_cols, summary, name):
    """Drop empty rows, label conflicts and duplicates; log each step."""
    summary.append((name, "raw", len(df), int(df["label"].sum())))
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip() != ""]
    df = df[df.groupby(key_cols[0])["label"].transform("nunique") == 1]
    summary.append((name, "after removing empty / conflicting", len(df), int(df["label"].sum())))
    for col in key_cols:
        df = df.drop_duplicates(col)
    summary.append((name, "after removing duplicates", len(df), int(df["label"].sum())))
    return df


def screen(df, pipeline_kind, candidates, data_name):
    """Mark rows found in each screened model's training data -> (unseen mask, report rows)."""
    masks, report = {}, []
    for model, (kind, (repo, rev, files, cols)) in C.TRAINING_DATA.items():
        if kind != pipeline_kind:
            continue
        train_text = training_text(repo, rev, files, cols)
        if kind == "email":
            exact, near = email_keys(train_text)
            masks[model] = df["exact"].isin(exact) | df["near"].isin(near[near != ""])
        else:
            masks[model] = df["key"].isin(url_key(train_text))
        report.append({"pipeline": kind, "our_data": data_name, "model": model, "training_data": repo,
                       "our_rows_seen": int(masks[model].sum()),
                       "share_seen": round(masks[model].mean(), 4),
                       "candidate": model in candidates})
    unseen = ~pd.concat([masks[m] for m in candidates], axis=1).any(axis=1)
    return unseen, report


TRAINING_TEXT_CACHE = {}   # (repo, files) -> texts, so each training set is read once


def training_text(repo, rev, files, cols):
    """Texts of one model's training data (kept in memory for the second email source)."""
    key = (repo, tuple(files))
    if key not in TRAINING_TEXT_CACHE:
        TRAINING_TEXT_CACHE[key] = load_hub_table(repo, rev, files, cols)[cols[0]].dropna()
    return TRAINING_TEXT_CACHE[key]


def load_emails(dataset, label_map, source, summary):
    """Download one email source, give it the shared columns and clean it."""
    repo, rev, files, (text_col, label_col) = dataset
    raw = load_hub_table(repo, rev, files, [text_col, label_col])
    labels = raw[label_col].map(label_map) if label_map else raw[label_col]
    emails = pd.DataFrame({"source": source, "source_row": raw.index, "text": raw[text_col], "label": labels})
    emails["exact"], emails["near"] = email_keys(emails["text"])
    return clean(emails, ["exact", "near"], summary, f"email {source}")


def main():
    C.DATA_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    summary = []

    # --- Pipeline 1 data: emails (two sources) -------------------------------
    classic = load_emails(C.EMAIL_DATASET, C.EMAIL_LABELS, C.CLASSIC, summary)
    modern = load_emails(C.MODERN_EMAIL_DATASET, None, C.MODERN, summary)
    # an email already in the classic source must not come back through the modern one
    modern = modern[~modern["exact"].isin(classic["exact"]) & ~modern["near"].isin(classic["near"])]

    classic_unseen, classic_report = screen(classic, "email", C.EMAIL_CANDIDATES, C.CLASSIC)
    modern_unseen, modern_report = screen(modern, "email", C.EMAIL_CANDIDATES, C.MODERN)
    email_report = classic_report + modern_report

    modern_rest, modern_test = train_test_split(
        modern[modern_unseen], test_size=C.MODERN_TEST_SHARE,
        stratify=modern.loc[modern_unseen, "label"], random_state=C.SEED)
    test = pd.concat([classic[classic_unseen], modern_test])
    pool = pd.concat([classic[~classic_unseen], modern[~modern_unseen], modern_rest])
    # stratify on source and label together, so both splits keep the same mix
    train, val = train_test_split(pool, test_size=C.VAL_SHARE, random_state=C.SEED,
                                  stratify=pool["source"] + pool["label"].astype(str))
    for split, part in [("train", train), ("val", val), ("test", test)]:
        part[["source", "source_row", "text", "label"]].to_csv(C.DATA_DIR / f"email_{split}.csv", index=False)
        summary.append(("email", split, len(part), int(part["label"].sum())))
        for source, rows in part.groupby("source"):
            summary.append((f"email {source}", split, len(rows), int(rows["label"].sum())))

    # --- Pipeline 2 data: URLs ----------------------------------------------
    repo, rev, files, (text_col, label_col) = C.URL_DATASET
    raw = load_hub_table(repo, rev, files, [text_col, label_col])
    urls = pd.DataFrame({"source_row": raw.index, "text": raw[text_col], "label": raw[label_col]})
    urls["key"] = url_key(urls["text"])
    urls = clean(urls, ["key"], summary, "url")

    unseen, url_report = screen(urls, "url", C.URL_CANDIDATES, "url")
    summary.append(("url", "unseen by all candidates", int(unseen.sum()), int(urls.loc[unseen, "label"].sum())))
    url_test, _ = train_test_split(urls[unseen], train_size=C.URL_TEST_SIZE,
                                   stratify=urls.loc[unseen, "label"], random_state=C.SEED)
    url_test[["source_row", "text", "label"]].to_csv(C.DATA_DIR / "url_test.csv", index=False)
    summary.append(("url", "test", len(url_test), int(url_test["label"].sum())))

    # --- Save and print the evidence for the report ---------------------------
    screening = pd.DataFrame(email_report + url_report)
    screening.to_csv(C.RESULTS_DIR / "leakage_screening.csv", index=False)
    table = pd.DataFrame(summary, columns=["dataset", "stage", "rows", "phishing"])
    table["legitimate"] = table["rows"] - table["phishing"]
    table.to_csv(C.RESULTS_DIR / "dataset_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print("\nLeakage screening (share of our rows found in each model's training data):")
    print(screening.to_string(index=False))
    print("\nDataset summary:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
