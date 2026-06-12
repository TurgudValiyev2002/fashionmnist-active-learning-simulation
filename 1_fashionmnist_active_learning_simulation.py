from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.append(str(ROOT.parent))
from experiment_utils import SEED, load_idx_dataset


def select_batch(strategy: str, model, x_pool: np.ndarray, batch_size: int, rng: np.random.Generator):
    if strategy == "random" or model is None:
        return rng.choice(np.arange(len(x_pool)), size=batch_size, replace=False)
    probs = model.predict_proba(x_pool)
    if strategy == "least_confidence":
        score = 1 - probs.max(axis=1)
    elif strategy == "margin":
        sorted_probs = np.sort(probs, axis=1)
        score = -(sorted_probs[:, -1] - sorted_probs[:, -2])
    else:
        raise ValueError(strategy)
    return np.argsort(score)[-batch_size:]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    x_train_img, y_train, x_test_img, y_test = load_idx_dataset("fashionmnist", train_limit=8000, test_limit=2500)
    scaler = StandardScaler()
    x_all = scaler.fit_transform(x_train_img.reshape(len(x_train_img), -1))
    x_test = scaler.transform(x_test_img.reshape(len(x_test_img), -1))
    budgets = [200, 500, 1000, 2000, 4000]
    strategies = ["random", "least_confidence", "margin"]
    rows = []
    rng = np.random.default_rng(SEED)
    for strategy in strategies:
        labeled = []
        pool = list(range(len(x_all)))
        model = None
        for budget in budgets:
            need = budget - len(labeled)
            chosen_local = select_batch(strategy, model, x_all[pool], need, rng)
            chosen = [pool[i] for i in chosen_local]
            labeled.extend(chosen)
            pool = [idx for idx in pool if idx not in set(chosen)]
            model = LogisticRegression(max_iter=250, random_state=SEED, n_jobs=-1, solver="saga")
            model.fit(x_all[labeled], y_train[labeled])
            pred = model.predict(x_test)
            rows.append({
                "strategy": strategy,
                "label_budget": budget,
                "accuracy": accuracy_score(y_test, pred),
                "macro_f1": f1_score(y_test, pred, average="macro"),
            })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "active_learning_metrics.csv", index=False)
    auc = metrics.groupby("strategy").apply(lambda df: np.trapz(df["accuracy"], df["label_budget"])).reset_index(name="accuracy_budget_auc")
    auc.to_csv(RESULTS / "active_learning_auc.csv", index=False)

    plt.figure(figsize=(8, 5))
    for strategy in strategies:
        sub = metrics[metrics["strategy"] == strategy]
        plt.plot(sub["label_budget"], sub["accuracy"], marker="o", label=strategy)
    plt.xlabel("Labeled training examples")
    plt.ylabel("Test accuracy")
    plt.ylim(0, 1)
    plt.title("FashionMNIST active learning simulation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_by_label_budget.png", dpi=180)
    plt.close()
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
