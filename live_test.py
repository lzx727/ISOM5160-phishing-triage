"""Step 7 - run the 30 realistic test emails through the app's own triage code.

data/live_test_emails.csv holds new emails written for this project (not taken
from any dataset): 15 phishing, 15 legitimate, in English like the users' work.
An email is correct when the triage decision matches the truth: phishing must
be flagged (High or Medium) and a legitimate email must be Low. The same
emails are then pasted into the deployed app to confirm identical output.

    python live_test.py           # uses the Hub model, exactly like the app
    python live_test.py --local   # uses models/phishing-email-finetuned

Output: results/live_test_results.csv
"""
import argparse

import pandas as pd

import config as C
from triage import load_app_models, triage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="use the local fine-tuned model folder")
    args = parser.parse_args()
    email_clf, url_clf = load_app_models(C.FINETUNED_DIR if args.local else C.FINETUNED_HUB_ID)

    rows = []
    for t in pd.read_csv(C.DATA_DIR / "live_test_emails.csv").itertuples():
        result = triage(t.email_text, email_clf, url_clf)
        is_phishing, flagged = t.true_label == "phishing", result["level"] != "Low"
        rows.append({
            "id": t.id, "scenario": t.scenario, "true_label": t.true_label,
            "verdict": result["verdict"], "confidence": round(result["confidence"], 3),
            "links": len(result["urls"]),
            "high_risk_links": sum(u["Risk"] == "High" for u in result["urls"]),
            "risk_level": result["level"],
            "correct": flagged == is_phishing,
            "email_model_alone_correct": (result["verdict"] == "PHISHING") == is_phishing,
            "error_type": "" if flagged == is_phishing else ("missed phishing" if is_phishing else "false alarm"),
        })
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS_DIR / "live_test_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.drop(columns=["scenario"]).to_string(index=False))
    print(f"\nCorrect: {table['correct'].sum()} / {len(table)} "
          f"(email model alone: {table['email_model_alone_correct'].sum()} / {len(table)})")
    print(f"Missed phishing: {(table['error_type'] == 'missed phishing').sum()}, "
          f"false alarms: {(table['error_type'] == 'false alarm').sum()}")


if __name__ == "__main__":
    main()
