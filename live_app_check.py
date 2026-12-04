"""Step 7b - enter the 30 live-test emails into the running app in a browser.

Drives the Streamlit app with headless Google Chrome (Playwright), reads the
verdict and risk level shown for each email, saves two screenshots for the
report, and checks the app against results/live_test_results.csv.

    pip install playwright                     # uses the installed Google Chrome
    python live_app_check.py https://<app>.streamlit.app

Outputs: results/live_app_check.csv, results/screenshots/*.png
"""
import re
import sys

import pandas as pd
from playwright.sync_api import sync_playwright

import config as C

RESULT_PATTERN = re.compile(r"Verdict: (PHISHING|LEGITIMATE) \((\d+)% confidence\)\. Risk level: (\w+)\.")
SCREENSHOTS = {"P01": "app_high_risk.png", "L05": "app_low_risk.png"}
TIMEOUT_MS = 180_000            # the first email also waits for the models to load


def app_frame(page):
    """Streamlit Cloud shows the app inside an iframe; locally it is the page itself."""
    for _ in range(TIMEOUT_MS // 1000):
        for frame in page.frames:
            if frame.get_by_role("button", name="Analyse email").count():
                return frame
        page.wait_for_timeout(1000)
    raise TimeoutError("the app did not load")


def check_email(page, url, email_text):
    """Fresh session per email, so every result on screen belongs to this email."""
    page.goto(url)
    app = app_frame(page)
    box = app.get_by_label("Reported email (subject and body)")
    box.fill(email_text)
    box.press("Tab")                                   # commit the text before clicking
    app.get_by_role("button", name="Analyse email").click()
    alert = app.get_by_text(RESULT_PATTERN)
    alert.wait_for(timeout=TIMEOUT_MS)
    return RESULT_PATTERN.search(alert.inner_text()).groups()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python live_app_check.py <app URL>")
    url = sys.argv[1]
    expected = pd.read_csv(C.RESULTS_DIR / "live_test_results.csv").set_index("id")
    shots = C.RESULTS_DIR / "screenshots"
    shots.mkdir(exist_ok=True)
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 1500})   # tall: the app scrolls inside
        for t in pd.read_csv(C.DATA_DIR / "live_test_emails.csv").itertuples():
            try:
                verdict, confidence, level = check_email(page, url, t.email_text)
            except Exception as err:                   # record the failure, keep testing
                print(f"{t.id}: failed ({err})")
                rows.append({"id": t.id, "app_url": url, "app_verdict": "error", "app_risk_level": "error", "matches_script": False})
                continue
            if t.id in SCREENSHOTS:
                app_frame(page).get_by_text("Overall risk level").wait_for(timeout=TIMEOUT_MS)
                page.screenshot(path=shots / SCREENSHOTS[t.id], full_page=True)
            ref = expected.loc[t.id]
            same = verdict == ref["verdict"] and level == ref["risk_level"]
            rows.append({"id": t.id, "app_url": url, "app_verdict": verdict, "app_confidence": int(confidence) / 100,
                         "app_risk_level": level, "matches_script": same})
            print(f"{t.id}: {level:6s} {verdict:10s} {confidence:>3s}%  {'same as live_test.py' if same else 'DIFFERENT'}")
        browser.close()
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS_DIR / "live_app_check.csv", index=False)
    print(f"\nApp output identical to live_test.py for {int(table['matches_script'].sum())} of {len(table)} emails.")


if __name__ == "__main__":
    main()
