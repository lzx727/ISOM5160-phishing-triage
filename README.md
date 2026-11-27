# Phishing Email Triage for SOC Analysts (ISOM5160 group project)

Course project prototype for **HSBC Hong Kong** (https://www.hsbc.com.hk) — not affiliated with or endorsed by HSBC.

Two Hugging Face pipelines:
1. **Email classifier** (fine-tuned): phishing vs legitimate email text.
2. **URL classifier** (pretrained): risk score for every link found in the email.

## Run order
| Step | Script | Output |
|---|---|---|
| 1 | `prepare_data.py` | `data/*.csv`, `results/leakage_screening.csv` |
| 2 | `compare_models.py` | `results/model_comparison.csv` |
| 4 | `finetune.py` | `models/phishing-email-finetuned/` (+ Hub upload) |
| 5 | `evaluate_finetuned.py` | `results/pretrained_vs_finetuned.csv` |
| 6 | `app.py` | Streamlit app |
| 7 | `live_test.py` | `results/live_test_results.csv` |
| 8 | `build_workbook.py` | `Experimental_results.xlsx` |

```bash
pip install -r requirements-dev.txt
python prepare_data.py
```
