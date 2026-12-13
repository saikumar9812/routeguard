# routeguard

**Let the small model answer only when it can promise it's right.**

Calling an LLM on every request is the easy way to build a classifier. It's also the slow, heavy way.

A small model is almost instant and right most of the time. The hard part is knowing *when* it's right. Most cascades guess: pick a confidence like 0.9 and hope.

routeguard doesn't guess. You pick the error you can live with, say 2%. It picks the threshold so the small model's mistakes stay under that line, with a statistical guarantee. Everything below the line goes to the LLM.

![Accuracy vs share of queries sent to the LLM](results/cascade_accuracy_vs_llm_share.png)

Read the story: [Send a third of your queries to the LLM and beat it on accuracy](https://medium.com/@saikumar98125/send-a-third-of-your-queries-to-the-llm-and-beat-it-on-accuracy-95497fc4b1f7).

## Why I built it

Builders are saying it out loud. One r/LLMDevs thread is called [Stop Using LLMs for Simple Classification](https://www.reddit.com/r/LLMDevs/comments/1mle65k/stop_using_llms_for_simple_classification_built/). Another, on r/learnmachinelearning, put [intent classification against LLM routing](https://www.reddit.com/r/learnmachinelearning/comments/1nlv26z/intent_classification_vs_llm_routing_i_tested/) head to head.

AWS is moving the same way. At re:Invent 2026 it announced [smart routing for Amazon Bedrock](https://builder.aws.com/content/3N3PVa47UnpL8pInbvTXC1Cb8CG/aws-reinvent-2026-every-ai-update-from-chips-to-agents), which picks a model for each request based on how hard it is.

What routing usually lacks is a promise. How often will the small model be wrong? routeguard answers that before you ship.

## What I found

I tested it on three intent benchmarks with two Amazon Bedrock models. The small model is TF-IDF plus logistic regression, 0.07 ms per query on a laptop.

| Benchmark | Small model alone | LLM alone | routeguard | Sent to the LLM |
|---|---|---|---|---|
| CLINC150, Nova Lite | 79.8% | 80.7% | **89.9%** | 24% |
| CLINC150, Nova Micro | 79.8% | 68.4% | **88.8%** | 24% |
| Banking77, Nova Lite | 90.7% | 69.6% | **90.3%** | 10% |
| HWU64, Nova Lite | 87.2% | 70.6% | **86.0%** | 16% |

routeguard rows use a 5% error target, calibrated on recent traffic, averaged over 200 random splits.

**It beat the LLM alone on every benchmark, by 9 to 21 points,** while sending it only 10 to 24% of the queries.

**On CLINC150 it beat both models,** with either LLM. Why? The two fail on different things. The LLM catches out-of-scope messages (84.7% of them, against 24.5% for the small model), and the small model's low confidence is exactly where those messages live. routeguard sends each query to the model that's better at it.

**The promise held every time.** Across 4 setups and 3 targets, the small model's error on the queries it kept stayed under the target in all 12 cases: 0.78% against a 1% target, 1.68% against 2%, 4.41% against 5% on CLINC150, and the same pattern everywhere else.

## How the promise works

You pick a target error `alpha` and a confidence `delta`. On a labelled calibration set, routeguard walks the confidence threshold from strict to loose. At each step it computes a one-sided Clopper-Pearson upper bound on the error, and stops before the bound crosses `alpha`. That's the Learn-then-Test recipe, in about 20 lines of Python.

The result: with probability at least `1 - delta`, the share of queries where the small model answers *and* is wrong stays at or below `alpha`.

I checked the promise where the true error is known. On synthetic data, over 400 trials, it held 92.5% of the time against a promised 90% (`tests/test_risk.py`).

Calibrate on recent traffic. When the mix of queries changes, recalibrate. [labellag](https://github.com/saikumar9812/labellag) tells you when.

## Try it

```python
from routeguard import fit_threshold

t = fit_threshold(conf_cal, small_pred_cal == y_cal, alpha=0.02, delta=0.1)
send_to_llm = conf_live < t
```

```bash
python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev,experiments]" "botocore[crt]"
pytest
python experiments/benchmarks.py banking77:nova-lite hwu64:nova-lite clinc150:nova-micro
python experiments/clinc_cascade.py
```

LLM answers are cached, so a rerun never calls Bedrock twice for the same query.

Data: [CLINC150](https://github.com/clinc/oos-eval) (Larson et al., 2019), [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (Casanueva et al., 2020), [HWU64](https://github.com/xliuhw/NLU-Evaluation-Data) (Liu et al., 2019). Method: Angelopoulos et al., "Learn then Test" (2021). License: MIT.
