from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL_ID, PRICE_KEY = "amazon.nova-lite-v1:0", "NovaLite"
session = boto3.Session(region_name="us-east-1")
runtime = session.client("bedrock-runtime")
labels = json.loads((BUILD / "clinc_labels.json").read_text())
texts = json.loads((BUILD / "clinc_test_text.json").read_text())
SYSTEM = [{"text": (
    "You classify a user's message to a virtual assistant into exactly one intent. "
    "Answer with the intent name only, copied exactly from the list below. "
    "If the message does not clearly match any intent, answer oos.\n" + "\n".join(labels)
)}]


def price_per_1k(usage_suffix: str) -> float:
    pricing = session.client("pricing")
    filters = [{"Type": "TERM_MATCH", "Field": "regionCode", "Value": "us-east-1"}, {"Type": "TERM_MATCH", "Field": "usagetype", "Value": f"USE1-{PRICE_KEY}-{usage_suffix}"}]
    product = json.loads(pricing.get_products(ServiceCode="AmazonBedrock", Filters=filters, MaxResults=1)["PriceList"][0])
    term = next(iter(product["terms"]["OnDemand"].values()))
    return float(next(iter(term["priceDimensions"].values()))["pricePerUnit"]["USD"])


def classify(i: int) -> dict:
    for attempt in range(8):
        try:
            r = runtime.converse(modelId=MODEL_ID, system=SYSTEM, messages=[{"role": "user", "content": [{"text": texts[i]}]}], inferenceConfig={"maxTokens": 12, "temperature": 0})
            raw = r["output"]["message"]["content"][0]["text"].strip().split()[0].strip(".,'\"`") if r["output"]["message"]["content"] else ""
            return {"i": i, "raw": raw, "label": raw if raw in labels else "oos", "in": r["usage"]["inputTokens"], "out": r["usage"]["outputTokens"]}
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException"):
                raise
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"gave up on {i}")


def main(limit: int | None = None) -> None:
    out_path = BUILD / "clinc_llm_nova_lite.jsonl"
    done = {json.loads(line)["i"] for line in out_path.read_text().splitlines()} if out_path.exists() else set()
    todo = [i for i in range(len(texts) if limit is None else limit) if i not in done]
    print(f"{len(done)} cached, {len(todo)} to classify", flush=True)
    with out_path.open("a") as f, ThreadPoolExecutor(max_workers=6) as pool:
        for n, row in enumerate(pool.map(classify, todo), 1):
            f.write(json.dumps(row) + "\n")
            if n % 500 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}", flush=True)
    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    tin, tout = sum(r["in"] for r in rows), sum(r["out"] for r in rows)
    pin, pout = price_per_1k("input-tokens"), price_per_1k("output-tokens")
    print(f"{len(rows)} classified; {tin} input + {tout} output tokens; cost = {tin}/1000*{pin} + {tout}/1000*{pout} = ${tin / 1000 * pin + tout / 1000 * pout:.4f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
