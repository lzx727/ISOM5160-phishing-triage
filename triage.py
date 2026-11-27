"""Shared inference and triage rules (used by app.py, live_test.py and the experiments).

Keeping one copy of this logic guarantees that the numbers in the report, the
live-app tests and the deployed app all come from exactly the same code.
"""
import re

from transformers import pipeline

import config as C

URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+", re.IGNORECASE)
TRAILING_PUNCTUATION = ".,;:!?"
RISK_LEVELS = {2: "High", 1: "Medium", 0: "Low"}   # number of warning signals -> level
ADVICE = {
    "High": "Do not click any link. Quarantine the email, block the flagged domain(s) "
            "and open an incident ticket.",
    "Medium": "Treat the email as suspicious. An analyst should check the sender and the "
              "links before the email is released.",
    "Low": "No phishing signal was found. The email can be released and the reporter "
           "told that it looks legitimate.",
}


def load_classifier(model_id, revision=None, token=None):
    """Text-classification pipeline on CPU that returns the score of every label."""
    return pipeline("text-classification", model=model_id, revision=revision,
                    token=token, device="cpu", top_k=None)


def phishing_scores(classifier, texts, label_map, max_tokens, batch_size=C.BATCH_SIZE):
    """P(phishing) for each text = sum of the scores of the labels that mean phishing."""
    outputs = classifier(list(texts), truncation=True, max_length=max_tokens, batch_size=batch_size)
    return [sum(o["score"] for o in out if label_map[o["label"]]) for out in outputs]


def extract_urls(text, limit=C.MAX_URLS):
    """Unique URLs in order of appearance; a dict keeps the order and removes repeats."""
    urls = dict.fromkeys(m.rstrip(TRAILING_PUNCTUATION) for m in URL_PATTERN.findall(text))
    return list(urls)[:limit]


def defang(url):
    """Show a URL so it cannot be clicked by mistake (hxxp, [.]), a common SOC convention."""
    return url.replace("http", "hxxp", 1).replace(".", "[.]")


def finetuned_source():
    """The local fine-tuned folder when it exists (after finetune.py), else the Hub copy."""
    return str(C.FINETUNED_DIR) if C.FINETUNED_DIR.exists() else C.FINETUNED_HUB_ID


def load_app_models(token=None):
    """Pipeline 1 (fine-tuned email model) and Pipeline 2 (selected URL model)."""
    url_spec = C.URL_CANDIDATES[C.APP_URL_MODEL]
    return (load_classifier(finetuned_source(), token=token),
            load_classifier(C.APP_URL_MODEL, url_spec["revision"], token))


def triage(text, email_clf, url_clf):
    """Combine both pipelines into one risk level, a sentence and a URL table."""
    email_score = phishing_scores(email_clf, [text], C.FINETUNED_LABELS, C.EMAIL_MAX_TOKENS)[0]
    urls = extract_urls(text)
    url_labels = C.URL_CANDIDATES[C.APP_URL_MODEL]["labels"]
    url_scores = phishing_scores(url_clf, urls, url_labels, C.URL_MAX_TOKENS) if urls else []

    is_phishing = email_score >= C.PHISHING_THRESHOLD
    risky = [s >= C.PHISHING_THRESHOLD for s in url_scores]
    level = RISK_LEVELS[int(is_phishing) + int(any(risky))]
    verdict = "PHISHING" if is_phishing else "LEGITIMATE"
    confidence = email_score if is_phishing else 1 - email_score
    url_rows = [{"URL": defang(u), "Risk": "High" if r else "Low", "Confidence": f"{(s if r else 1 - s):.0%}"}
                for u, s, r in zip(urls, url_scores, risky)]
    summary = (f"Verdict: {verdict} ({confidence:.0%} confidence). Risk level: {level}. "
               f"{sum(risky)} of {len(urls)} link(s) look malicious. {ADVICE[level]}")
    return {"verdict": verdict, "confidence": confidence, "email_score": email_score,
            "level": level, "urls": url_rows, "summary": summary}
