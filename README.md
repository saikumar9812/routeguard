# routeguard

Let a cheap model answer **only when its error is statistically guaranteed**, and send everything else to an LLM.

![Accuracy vs share of queries sent to the LLM](results/cascade_accuracy_vs_llm_share.png)

Write-up: [Send a third of your queries to the LLM and beat it on accuracy](https://medium.com/@saikumar98125/send-a-third-of-your-queries-to-the-llm-and-beat-it-on-accuracy-95497fc4b1f7) (Medium).

## The idea

A small classifier is fast and nearly free, but sometimes wrong. An LLM is better on hard cases, but costs money on every call. `routeguard` picks a confidence threshold so that, with probability at least `1 - delta`, the small model's errors on the queries it keeps stay at or below a target `alpha`:

```
P( small model wrong AND it answered ) <= alpha     (holds with probability >= 1 - delta)
```

The threshold is chosen on a labelled calibration set with a one-sided Clopper-Pearson bound and fixed-sequence testing (the Learn-then-Test recipe). Queries below the threshold go to the LLM.

```python
from routeguard import fit_threshold, evaluate_cascade

t = fit_threshold(conf_cal, small_pred_cal == y_cal, alpha=0.02, delta=0.1)
send_to_llm = conf_live < t
```

## Results: CLINC150 intents (150 intents + out-of-scope)

Small model: TF-IDF + logistic regression on CPU (0.07 ms per query). LLM: Amazon Nova Lite on Bedrock, zero-shot over the 151 labels. 5,500 test queries.

| | Accuracy | Share sent to the LLM | LLM cost |
|---|---|---|---|
| Small model only | 79.8% | 0% | $0 |
| LLM only (Nova Lite) | 80.7% | 100% | $0.041 per 1K queries |
| **Cascade, alpha = 0.02** | **89.9%** | **35%** | **$0.015 per 1K queries** |
| **Cascade, alpha = 0.05** | **89.9%** | **24%** | **$0.010 per 1K queries** |

Cascade rows: thresholds calibrated on recent traffic, mean of 200 random calibration/evaluation splits.

- **The cascade beats both models alone.** The two fail on different things: the LLM catches out-of-scope queries (84.7% recall vs 24.5% for the small model), and the small model's low confidence is exactly where those live.
- **The guarantee holds on average:** the small model's error on the queries it kept was 0.0168 at alpha = 0.02 and 0.0441 at alpha = 0.05. On synthetic data with a known true risk, the bound was violated in 7.5% of 400 trials, inside the promised 10% (`tests/test_risk.py`).
- **Distribution shift breaks it, as the theory says.** Calibrated on CLINC's official validation split (3% out-of-scope) and tested on its test split (18% out-of-scope), the small model's error on kept queries exceeded alpha at every level, e.g. 0.0131 at alpha = 0.01. Re-calibrating on recent traffic fixed it. Watch for shift (see [labellag](https://github.com/saikumar9812/labellag)) and recalibrate.

The whole Bedrock run, 5,500 queries with 3.7M input and 21K output tokens, cost **$0.2273**, computed from Bedrock's token counts and AWS Price List prices.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -e ".[dev,experiments]" "botocore[crt]"
pytest
python experiments/clinc_small.py       # small model + thresholds (needs data/raw/clinc150_full.json)
python experiments/clinc_llm.py         # Nova Lite labels, cached and resumable (about $0.23)
python experiments/clinc_cascade.py     # results/cascade.json + chart
```

Data: [CLINC150](https://github.com/clinc/oos-eval) (Larson et al., 2019). Method: Angelopoulos et al., "Learn then Test" (2021). License: MIT.
