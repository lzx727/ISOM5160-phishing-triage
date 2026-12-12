# Phishing Email Triage for SOC Analysts

ISOM5160 group project: a course prototype for **HSBC Hong Kong** (https://www.hsbc.com.hk).
It is not affiliated with or endorsed by HSBC.

The app gives a first-pass triage of emails that staff report as suspicious:

| Pipeline | Hugging Face task | Model | Role |
|---|---|---|---|
| 1 | text-classification | fine-tuned email model (see `config.FINETUNED_HUB_ID`) | is the email text phishing? |
| 2 | text-classification | pretrained URL model (see `config.APP_URL_MODEL`) | is each link in the email malicious? |

**Live app:** https://isom5160-phishing-triage.streamlit.app · **Fine-tuned model:** https://huggingface.co/lzx727/isom5160-phishing-email-triage

The two signals are combined into **High / Medium / Low** risk, with a one-sentence action and tables for the analyst.

## Files
| Step | Script | Output |
|---|---|---|
| 1 | `prepare_data.py` | cleaned, leakage-aware splits in `data/`; `results/leakage_screening.csv`, `results/dataset_summary.csv` |
| 2 | `compare_models.py` | `results/model_comparison.csv` (3 candidates per pipeline) |
| 4 | `finetune.py` | `models/phishing-email-finetuned/`, `results/finetune_log.csv`, `results/finetune_validation.csv`, `results/finetuned_model_fingerprint.csv` (+ Hub upload) |
| 5 | `evaluate_finetuned.py` | `results/pretrained_vs_finetuned.csv` |
| 6 | `app.py` (+ `triage.py`) | Streamlit app |
| 7 | `live_test.py` | `results/live_test_results.csv` (30 new realistic emails) |
| 8 | `build_workbook.py` | `Experimental_results.xlsx` |

`config.py` holds every model ID, pinned revision, label map, path and threshold.
`triage.py` is the single copy of the inference and risk rules, shared by the app and the experiments.

## Reproduce
```bash
pip install -r requirements-dev.txt
python prepare_data.py        # downloads ~0.6 GB of pinned datasets into data/raw/
python compare_models.py
python finetune.py --push     # runs on the CPU (about 40 min); run `hf auth login` first for --push
python evaluate_finetuned.py
python live_test.py
python build_workbook.py
```
Datasets and models are pinned to exact Hub commits, so the splits and scores are reproducible.
The email data joins two sources, older spam-style mail (`classic`) and recent workplace-style mail (`modern`); see `config.py`.
Fine-tuning is fixed to the CPU so a rerun gives the same weights; `python finetune.py --check-hub` compares the saved model with the Hub copy.
Runtimes depend on the machine: the result files come from one laptop's CPU; a re-run on an Apple M4 Pro gave identical scores, about 1.5× faster.
`results/logs/` holds the console output of that run; `results/original_run/` (first version) and `results/run_classic_only_cpu/` (classic emails only, CPU) are earlier runs kept for comparison.

## Deploy (Streamlit Community Cloud)
- Main file `app.py`, Python **3.12** (Advanced settings).
- `requirements.txt` installs CPU-only PyTorch to keep the build and memory small.
- Optional secret `HF_TOKEN` (read-only Hugging Face token) avoids anonymous download limits; the models are public, so the app also runs without it.

## GenAI acknowledgment
The group used Claude (Anthropic) to help draft code, test emails and documentation. All outputs were reviewed and run by the group.
