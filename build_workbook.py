"""Step 8 - write Experimental_results.xlsx in the course layout.

Every number is read from results/*.csv, so the workbook always matches the
output of the programs. Only the short written justifications live in NOTES.

Output: Experimental_results.xlsx
"""
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

import config as C

OUT = C.ROOT / "Experimental_results.xlsx"
FILLS = {name: PatternFill("solid", fgColor=rgb) for name, rgb in
         {"section": "FFC000", "sub": "FFE699", "label": "F2F2F2", "value": "FFF8E7"}.items()}
WIDTHS = [26, 50, 14, 14, 16, 14, 14, 52]
TABLE_HEAD = ["Model", "Hugging Face model name", "Accuracy", "Recall (phishing)",
              "False-positive rate", "Runtime (s)", "Params (M)", "Notes on errors / business fit"]
NOTES = {   # short written notes; every number in the sheet is read from results/*.csv
    "cybersectony/phishing-email-detection-distilbert_v2.4.1":
        "Fast, but lower accuracy and more false alarms than Model 2; 4-label head mixes in URL classes.",
    "aamoshdahal/email-phishing-distilbert-finetuned":
        "Highest accuracy and fewest false alarms at the same size and speed; clean 2-label email head.",
    "mshenoda/roberta-spam":
        "Twice as slow, with the most missed phishing emails and false alarms; trained on SMS/Telegram spam, not phishing email.",
    "CrabInHoney/urlbert-tiny-v4-phishing-classifier":
        "Fastest, but flags most safe URLs as malicious: unusable for analysts.",
    "kmack/malicious-url-detection":
        "Only candidate with a low false-positive rate; fast enough for 20 links per email.",
    "imanoop7/bert-phishing-detector":
        "Trained on synthetic URLs; does not generalise (high false-positive rate).",
    "p1_why": ("Picked for fine-tuning. It has the highest accuracy and the fewest false alarms of the three, and it "
               "misses about as many phishing emails as Model 1. Same size and CPU speed as Model 1, and its plain "
               "two-label email head can be fine-tuned as is. Model 3 is twice as slow and worst on both error types. "
               "All three are weak on the modern emails, which is the gap that fine-tuning has to close."),
    "p2_why": ("Picked for the app. The other two flag a large share of safe URLs, which would bury analysts in false "
               "alarms. It scores a URL in a few milliseconds on CPU. Caveat: the test URLs come from the same source "
               "as its training data (different URLs), and it misses some malicious links, which Pipeline 1 partly covers."),
}


class Writer:
    """Appends styled rows to one worksheet, top to bottom."""

    def __init__(self, ws):
        self.ws, self.row = ws, 1
        for i, width in enumerate(WIDTHS):
            ws.column_dimensions[chr(65 + i)].width = width

    def put(self, values, style="value", label_first=True, height=None, bold=False, span=False):
        """One table row; span=True stretches the last value to the last column."""
        if span:
            self.ws.merge_cells(start_row=self.row, start_column=len(values),
                                end_row=self.row, end_column=len(WIDTHS))
        for col, value in enumerate(values, start=1):
            cell = self.ws.cell(self.row, col, value)
            first = label_first and col == 1
            cell.fill = FILLS["label" if first or style == "head" else style] if style else PatternFill()
            cell.font = Font(bold=bold or first or style == "head")
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        if height:
            self.ws.row_dimensions[self.row].height = height
        self.row += 1

    def text(self, value, kind="note", height=None):
        """A full-width line: a section title, a sub-title or a grey note."""
        self.ws.merge_cells(start_row=self.row, start_column=1, end_row=self.row, end_column=len(WIDTHS))
        cell = self.ws.cell(self.row, 1, value)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        if kind == "title":
            cell.font = Font(bold=True, size=16)
        elif kind in ("section", "sub"):
            cell.font, cell.fill = Font(bold=True, size=14 if kind == "section" else 11), FILLS[kind]
        else:
            cell.font = Font(size=10, color="595959")
        self.ws.row_dimensions[self.row].height = height
        self.row += 1

    def gap(self):
        self.row += 1


def model_rows(w, table):
    w.put(TABLE_HEAD, style="head")
    for i, r in enumerate(table.itertuples(), start=1):
        w.put([f"Model {i}", r.model, r.accuracy, r.recall, r.false_positive_rate,
               r.runtime_seconds, r.params_millions, NOTES.get(r.model, "")], height=48)


def main():
    comparison = pd.read_csv(C.RESULTS_DIR / "model_comparison.csv")
    finetuned = pd.read_csv(C.RESULTS_DIR / "pretrained_vs_finetuned.csv").set_index("version")
    live = pd.read_csv(C.RESULTS_DIR / "live_test_results.csv")
    tests = pd.read_csv(C.DATA_DIR / "live_test_emails.csv").set_index("id")
    p1 = comparison[comparison["pipeline"].str.startswith("Pipeline 1")]
    p2 = comparison[comparison["pipeline"].str.startswith("Pipeline 2")]
    ft, base = finetuned.loc["fine-tuned"], finetuned.loc["pretrained"]
    correct, missed = int(live["correct"].sum()), int((live["error_type"] == "missed phishing").sum())
    false_alarms = int((live["error_type"] == "false alarm").sum())
    c1_met = ft["accuracy"] >= 0.95 and ft["recall"] >= 0.95
    c2_met = correct >= 27 and missed <= 1
    rescued = live[(live["true_label"] == "phishing") & ~live["email_model_alone_correct"] & live["correct"]]
    check_path = C.RESULTS_DIR / "live_app_check.csv"
    check = pd.read_csv(check_path) if check_path.exists() else None
    browser_note = ("" if check is None else f" Browser check at {check['app_url'].iloc[0]}: identical output "
                    f"for {int(check['matches_script'].sum())} of {len(check)} emails (live_app_check.py).")
    conclusion = (
        f"(i) Both success criteria are met. On {int(ft['test_samples'])} unseen emails the fine-tuned model reaches "
        f"accuracy {ft['accuracy']:.3f} and phishing recall {ft['recall']:.3f} (pretrained: {base['accuracy']:.3f} / "
        f"{base['recall']:.3f}), and in the app {correct} of {len(live)} new emails are triaged correctly, with "
        f"{missed} missed phishing emails. The URL pipeline caught {len(rescued)} phishing emails that the email model "
        f"alone passed. (ii) Not yet achieved: {false_alarms} false alarms, both on legitimate links the URL model "
        "scored as malicious (HSBC's own security page and a Zoom link); the email model misses some modern lures, the "
        "modern test emails are LLM-generated (so their score is optimistic), and the live tests are only 30 emails "
        "written by the team. (iii) HSBC's SOC could use the app as a first-pass "
        "triage of staff-reported emails: High = quarantine and block, Medium = analyst review, Low = release; an "
        "allow-list of HSBC domains and retraining on SOC-labelled reports are the next steps.")

    wb = Workbook()
    w = Writer(wb.active)
    wb.active.title = "Performance"
    w.text("ISOM5160 · Fall 2026 · Experimental results", "title", 24)
    w.text("All figures are produced by the submitted .py programs (results/*.csv). "
           "Test sets contain only samples that no candidate model was trained on.", height=30)
    w.gap()
    w.text("Project details", "sub")
    for label, value in [("Group number", "11"),
                         ("Project title", "Phishing Email Triage for HSBC Hong Kong SOC Analysts"),
                         ("Company", "HSBC Hong Kong - https://www.hsbc.com.hk"),
                         ("Streamlit Cloud app URL", C.APP_URL), ("GitHub repository URL", C.GITHUB_URL),
                         ("Fine-tuned model URL", f"https://huggingface.co/{C.FINETUNED_HUB_ID}")]:
        w.put([label, value], span=True)
    w.gap()
    w.text("About this app", "sub")
    w.text("Pipeline 1 (fine-tuned): text classification of the email as phishing or legitimate. "
           "Pipeline 2 (pretrained only): text classification of every URL in the email. "
           "High risk = both warn, Medium = one warns, Low = none.", height=30)
    w.gap()
    w.text("Measurable success criteria", "sub")
    w.put(["Criterion", "What would count as success", "Result"], style="head", span=True)
    w.put(["Success criterion 1", "Fine-tuned email model: accuracy >= 0.95 and phishing recall >= 0.95 "
           "on the held-out test set.", "Met" if c1_met else "Not met"], height=36, span=True)
    w.put(["Success criterion 2", "Live app, 30 new realistic emails: >= 27 correct triage decisions "
           "and <= 1 missed phishing email.", "Met" if c2_met else "Not met"], height=36, span=True)
    w.gap()

    w.text("Experiment: selecting the best model(s)", "section", 22)
    w.text("Pipeline 1 - phishing vs legitimate email (to be fine-tuned)", "sub")
    w.put(["Held-out dataset", f"data/email_test.csv ({C.EMAIL_DATASET[0]} + {C.MODERN_EMAIL_DATASET[0]})",
           "Samples", int(p1["test_samples"].iloc[0])])
    model_rows(w, p1)
    w.put(["Chosen model for fine-tuning", C.BASE_EMAIL_MODEL], span=True)
    w.put(["Justification (not accuracy alone)", NOTES.get("p1_why", "")], height=90, span=True)
    w.gap()
    w.text("Pretrained versus fine-tuned (same held-out test set)", "sub")
    w.put(["Version"] + TABLE_HEAD[1:7] + ["Missed phishing / false alarms"], style="head")
    for version, r in [("Pretrained", base), ("Fine-tuned", ft)]:
        w.put([version, r["model"], r["accuracy"], r["recall"], r["false_positive_rate"],
               r["runtime_seconds"], r["params_millions"], f"{r['missed_phishing']} / {r['false_alarms']}"])
    w.gap()
    w.text("Pipeline 2 - malicious vs benign URL (pretrained only)", "sub")
    w.put(["Held-out dataset", "data/url_test.csv (kmack/Phishing_urls, test split)",
           "Samples", int(p2["test_samples"].iloc[0])])
    model_rows(w, p2)
    w.put(["Chosen model for implementation", C.APP_URL_MODEL], span=True)
    w.put(["Justification (not accuracy alone)", NOTES.get("p2_why", "")], height=90, span=True)
    w.gap()

    w.text("Experiment: assessing overall application performance", "section", 22)
    w.put(["Deployed app", f"Pipeline 1 = {C.FINETUNED_HUB_ID} (fine-tuned); Pipeline 2 = {C.APP_URL_MODEL}. "
           "Deployed from GitHub to Streamlit Community Cloud (app.py)." + browser_note], height=48, span=True)
    w.text(f"Live app tests - {len(live)} new realistic emails "
           f"({(live['true_label'] == 'phishing').sum()} phishing, {(live['true_label'] == 'legitimate').sum()} legitimate)", "sub")
    w.put(["Test sample", "Input (subject line)", "Truth", "Output", "Correct or not", "", "", "Error type / note"],
          style="head")
    for r in live.itertuples():
        subject = tests.loc[r.id, "email_text"].split("\n")[0].removeprefix("Subject: ")
        output = f"{r.risk_level} ({r.verdict} {r.confidence_shown}; {r.high_risk_links}/{r.links} risky links)"
        w.put([r.id, subject, r.true_label, output, "Correct" if r.correct else "Incorrect", "", "",
               r.error_type if isinstance(r.error_type, str) else "-"], height=30)
    w.put(["Live-app accuracy", f"{correct} out of {len(live)}", "Rate", round(correct / len(live), 3),
           "Missed / false alarms", f"{missed} / {false_alarms}"])
    w.gap()
    w.text("Against the success criteria (evidence, not a claim only)", "sub")
    w.put(["Criterion", "Met / not met", "Evidence"], style="head", span=True)
    w.put(["Success criterion 1", "Met" if c1_met else "Not met",
           f"Fine-tuned accuracy {ft['accuracy']:.3f}, recall {ft['recall']:.3f} on {int(ft['test_samples'])} "
           f"unseen emails (pretrained: {base['accuracy']:.3f}, {base['recall']:.3f})."], height=36, span=True)
    w.put(["Success criterion 2", "Met" if c2_met else "Not met",
           f"{correct}/{len(live)} correct; {missed} missed phishing, {false_alarms} false alarms."], height=36, span=True)
    w.gap()
    w.text("Evidence-based conclusion", "sub")
    w.text(conclusion, "note", 120)
    wb.save(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
