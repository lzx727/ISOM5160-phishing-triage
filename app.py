"""Streamlit app - phishing email triage for HSBC Hong Kong SOC analysts (Step 6).

Pipeline 1: our fine-tuned email classifier (public Hugging Face model).
Pipeline 2: the selected pretrained URL classifier, run on every link found.
Load limits for the free CPU instance: both models load once per server
process (st.cache_resource), inputs are truncated (256 / 64 tokens), and the
email length and the number of scored links are capped (config.py).

GenAI acknowledgment: code drafted with help from Claude (Anthropic) and
reviewed and tested by the group.
"""
import pandas as pd
import streamlit as st

import config as C
from triage import load_app_models, triage

EXAMPLES = {
    "(paste a reported email)": "",
    "Example: suspicious email": (
        "Subject: Action required - your mailbox will be suspended\n\n"
        "Dear user,\nWe detected unusual sign-in activity on your account. To avoid suspension "
        "within 24 hours, confirm your identity here: http://hsbc-mail-verify.com/login.php\n\n"
        "IT Service Desk"),
    "Example: routine email": (
        "Subject: Risk review moved to Thursday\n\n"
        "Hi all,\nThis week's risk review is moved to Thursday 3pm in Room 12B. "
        "The agenda will be shared in the meeting chat.\n\nThanks,\nKaren"),
}
LEVEL_BOX = {"High": st.error, "Medium": st.warning, "Low": st.success}


def hf_token():
    """Optional Hugging Face token from Streamlit secrets (avoids anonymous rate limits)."""
    try:
        return st.secrets.get("HF_TOKEN")
    except Exception:                  # no secrets file when run locally
        return None


@st.cache_resource(show_spinner="Loading the two models (first visit only)...")
def get_models():
    return load_app_models(token=hf_token())


def held_out_result():
    """One-line accuracy statement taken from the experiment output file."""
    path = C.RESULTS_DIR / "pretrained_vs_finetuned.csv"
    if not path.exists():
        return ""
    row = pd.read_csv(path).set_index("version").loc["fine-tuned"]
    return (f"Held-out test ({row['test_samples']:,} unseen emails): accuracy {row['accuracy']:.1%}, "
            f"phishing recall {row['recall']:.1%}.")


def sidebar():
    with st.sidebar:
        st.header("How it works")
        st.markdown(
            f"1. **Email model** (fine-tuned): [{C.FINETUNED_HUB_ID}](https://huggingface.co/{C.FINETUNED_HUB_ID})\n"
            f"2. **URL model** (pretrained): [{C.APP_URL_MODEL}](https://huggingface.co/{C.APP_URL_MODEL})\n\n"
            f"A score of {C.PHISHING_THRESHOLD:.0%} or more counts as a warning.\n\n"
            "- **High**: email and at least one link warn\n"
            "- **Medium**: only one of them warns\n"
            "- **Low**: no warning")
        st.caption(held_out_result())


def main():
    st.set_page_config(page_title="Phishing Email Triage", page_icon="🛡️")
    st.title("Phishing Email Triage")
    st.caption("ISOM5160 course prototype for HSBC Hong Kong SOC analysts - not affiliated with "
               "or endorsed by HSBC. The result supports, but does not replace, analyst review.")
    sidebar()

    choice = st.selectbox("Start from", list(EXAMPLES))
    text = st.text_area("Reported email (subject and body)", value=EXAMPLES[choice],
                        height=220, max_chars=C.MAX_EMAIL_CHARS)
    if not st.button("Analyse email", type="primary"):
        return
    if not text.strip():
        st.warning("Please paste an email first.")
        return
    try:
        with st.spinner("Analysing..."):
            email_clf, url_clf = get_models()
            result = triage(text, email_clf, url_clf)
    except Exception as err:
        st.error(f"The analysis could not run ({err}). Please try again in a minute.")
        return

    LEVEL_BOX[result["level"]](result["summary"])
    high_links = sum(u["Risk"] == "High" for u in result["urls"])
    st.subheader("Summary")
    st.table(pd.DataFrame([
        {"Check": "Email content (Pipeline 1)", "Result": result["verdict"],
         "Confidence": f"{result['confidence']:.0%}"},
        {"Check": "Links (Pipeline 2)", "Result": f"{high_links} of {len(result['urls'])} high risk",
         "Confidence": "see table below" if result["urls"] else "\u2014"},
        {"Check": "Overall risk level", "Result": result["level"], "Confidence": "\u2014"},
    ]).set_index("Check"))
    st.subheader("Links found")
    st.caption("Links are shown defanged (hxxp, [.]) so they cannot be opened by mistake.")
    if result["urls"]:
        st.table(pd.DataFrame(result["urls"]).set_index("URL"))
    else:
        st.info("No links were found in this email.")


main()
