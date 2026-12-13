from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from routeguard import fit_threshold

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data" / "raw" / "clinc150_full.json").read_text())
OUT = ROOT / "build"


def split(*names: str) -> tuple[list[str], list[str]]:
    rows = [r for name in names for r in DATA[name]]
    return [r[0] for r in rows], [r[1] for r in rows]


def main() -> None:
    X_train, y_train = split("train", "oos_train")
    X_cal, y_cal = split("val", "oos_val")
    X_test, y_test = split("test", "oos_test")
    labels = sorted(set(y_train))
    index = {lab: i for i, lab in enumerate(labels)}

    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])
    model = make_pipeline(features, LogisticRegression(C=20, max_iter=3000))
    start = time.perf_counter()
    model.fit(X_train, y_train)
    print(f"trained on {len(X_train)} rows in {time.perf_counter() - start:.1f}s")

    def scores(X):
        t0 = time.perf_counter()
        proba = model.predict_proba(X)
        ms = (time.perf_counter() - t0) / len(X) * 1000
        return proba.max(1), np.array([index[c] for c in model.classes_[proba.argmax(1)]]), ms

    conf_cal, pred_cal, _ = scores(X_cal)
    conf_test, pred_test, ms = scores(X_test)
    yc, yt = np.array([index[c] for c in y_cal]), np.array([index[c] for c in y_test])
    print(f"small model accuracy: calibration {np.mean(pred_cal == yc):.4f}, test {np.mean(pred_test == yt):.4f}; {ms:.3f} ms/query on CPU")

    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "clinc_small.npz", conf_cal=conf_cal, pred_cal=pred_cal, y_cal=yc, conf_test=conf_test, pred_test=pred_test, y_test=yt)
    (OUT / "clinc_labels.json").write_text(json.dumps(labels))
    (OUT / "clinc_test_text.json").write_text(json.dumps(X_test))

    print("alpha  threshold  test_deferral  test_small_error_on_accepted")
    for alpha in (0.01, 0.02, 0.03, 0.05):
        t = fit_threshold(conf_cal, pred_cal == yc, alpha=alpha, delta=0.1)
        accepted = conf_test >= t
        print(f"{alpha:<6} {t:<10.4f} {np.mean(~accepted):<14.3f} {np.mean(accepted & (pred_test != yt)):.4f}")


if __name__ == "__main__":
    main()
