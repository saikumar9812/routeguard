from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import numpy as np
from botocore.exceptions import ClientError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline

from routeguard import evaluate_cascade, fit_threshold

ROOT = Path(__file__).resolve().parents[1]
RAW, BUILD, RESULTS = ROOT / "data" / "raw", ROOT / "build", ROOT / "results"
MODELS = {"nova-lite": "amazon.nova-lite-v1:0", "nova-micro": "amazon.nova-micro-v1:0"}
session = boto3.Session(region_name="us-east-1")
runtime = session.client("bedrock-runtime")


def load(name: str):
    if name == "clinc150":
        d = json.loads((RAW / "clinc150_full.json").read_text())
        get = lambda *ks: ([r[0] for k in ks for r in d[k]], [r[1] for k in ks for r in d[k]])  # noqa: E731
        return get("train", "oos_train"), get("val", "oos_val"), get("test", "oos_test")
    if name == "banking77":
        rows = lambda f: list(csv.DictReader((RAW / f).open(encoding="utf-8")))  # noqa: E731
        tr, te = rows("banking77_train.csv"), rows("banking77_test.csv")
        Xtr, Xcal, ytr, ycal = train_test_split([r["text"] for r in tr], [r["category"] for r in tr], test_size=0.15, stratify=[r["category"] for r in tr], random_state=0)
        return (Xtr, ytr), (Xcal, ycal), ([r["text"] for r in te], [r["category"] for r in te])
    if name == "hwu64":
        rows = list(csv.DictReader((RAW / "hwu64.csv").open(encoding="utf-8"), delimiter=";"))
        seen, X, y = set(), [], []
        for r in rows:
            text, label = (r.get("answer") or "").strip(), f"{r['scenario']}_{r['intent']}"
            if text and (text.lower(), label) not in seen:
                seen.add((text.lower(), label))
                X.append(text)
                y.append(label)
        Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
        Xcal, Xte, ycal, yte = train_test_split(Xrest, yrest, test_size=2 / 3, stratify=yrest, random_state=0)
        return (Xtr, ytr), (Xcal, ycal), (Xte, yte)
    raise ValueError(name)


def small_model(train, cal, test, labels):
    idx = {lab: i for i, lab in enumerate(labels)}
    feats = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))])
    model = make_pipeline(feats, LogisticRegression(C=20, max_iter=3000)).fit(*train)

    def run(X):
        p = model.predict_proba(X)
        return p.max(1), np.array([idx[c] for c in model.classes_[p.argmax(1)]])

    (cc, pc), (ct, pt) = run(cal[0]), run(test[0])
    return cc, pc, np.array([idx[c] for c in cal[1]]), ct, pt, np.array([idx[c] for c in test[1]])



def llm_labels(dataset: str, llm: str, texts: list[str], labels: list[str], fallback: str):
    model_id = MODELS[llm]
    system = [{"text": "You classify a user's message to a virtual assistant into exactly one intent. Answer with the intent name only, copied exactly from the list below." + (f" If the message does not clearly match any intent, answer {fallback}." if fallback == "oos" else "") + "\n" + "\n".join(labels)}]
    path = BUILD / f"{dataset}_{llm}.jsonl"
    done = {json.loads(line)["i"]: json.loads(line) for line in path.read_text().splitlines()} if path.exists() else {}

    def classify(i):
        for attempt in range(8):
            try:
                r = runtime.converse(modelId=model_id, system=system, messages=[{"role": "user", "content": [{"text": texts[i]}]}], inferenceConfig={"maxTokens": 16, "temperature": 0})
                content = r["output"]["message"]["content"]
                raw = content[0]["text"].strip().split()[0].strip(".,'\"`") if content and content[0].get("text", "").strip() else ""
                return {"i": i, "raw": raw, "label": raw if raw in labels else fallback, "in": r["usage"]["inputTokens"], "out": r["usage"]["outputTokens"]}
            except ClientError as e:
                if e.response["Error"]["Code"] not in ("ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException", "ModelErrorException", "InternalServerException", "ModelTimeoutException"):
                    raise
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(i)

    todo = [i for i in range(len(texts)) if i not in done]
    with path.open("a") as f, ThreadPoolExecutor(max_workers=6) as pool:
        for row in pool.map(classify, todo):
            f.write(json.dumps(row) + "\n")
            done[row["i"]] = row
    rows = [done[i] for i in range(len(texts))]
    return np.array([labels.index(r["label"]) for r in rows]), sum(r["in"] for r in rows), sum(r["out"] for r in rows)


def evaluate(dataset: str, llm: str) -> dict:
    train, cal, test = load(dataset)
    labels = sorted(set(train[1]) | set(cal[1]) | set(test[1]))
    cc, pc, yc, ct, pt, yt = small_model(train, cal, test, labels)
    fallback = "oos" if "oos" in labels else labels[0]
    llm_pred, tin, tout = llm_labels(dataset, llm, test[0], labels, fallback)
    out = {"dataset": dataset, "llm": llm, "intents": len(labels), "test_queries": len(yt), "small_only_accuracy": float(np.mean(pt == yt)), "llm_only_accuracy": float(np.mean(llm_pred == yt)), "cascade": []}
    for a in (0.01, 0.02, 0.05):
        rng, res = np.random.default_rng(0), []
        for _ in range(200):
            idx = rng.permutation(len(yt))
            c, e = idx[: len(yt) // 2], idx[len(yt) // 2:]
            t = fit_threshold(ct[c], pt[c] == yt[c], alpha=a, delta=0.1)
            res.append(evaluate_cascade(ct[e], pt[e], llm_pred[e], yt[e], t, 0.0, 1.0))
        m = {k: float(np.mean([r[k] for r in res])) for k in ("deferral_rate", "accuracy", "small_error_on_accepted")}
        out["cascade"].append({"alpha": a, **m})
    return out


def main(jobs: list[str]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "benchmarks.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for job in jobs:
        dataset, llm = job.split(":")
        results[job] = evaluate(dataset, llm)
        r = results[job]
        best = max(r["cascade"], key=lambda c: c["accuracy"])
        print(f"{job}: small {r['small_only_accuracy']:.3f} llm {r['llm_only_accuracy']:.3f} cascade(best alpha={best['alpha']}) {best['accuracy']:.3f} at {best['deferral_rate']:.0%} to LLM", flush=True)
        path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["banking77:nova-lite", "hwu64:nova-lite", "clinc150:nova-micro"])
