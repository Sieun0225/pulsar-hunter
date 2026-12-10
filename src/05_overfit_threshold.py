# 05_overfit_threshold.py
# 목적 1 (과적합): 결정 트리의 max_depth(나무 깊이)를 1~20 으로 바꾸며
#                  Train 점수와 Valid 점수를 같이 그린다. 두 선이 벌어지면 과적합.
# 목적 2 (임계값): Valid 1등 모델(로지스틱 회귀)의 '펄서로 판정하는 기준 확률'을 옮겨 가며
#                  정밀도(Precision)와 재현율(Recall)이 어떻게 바뀌는지 그린다.
# Test 는 읽지 않는다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FIG_DIR, RANDOM_STATE, load_split, make_pipeline,  # noqa: E402
                    recall_precision_at_budget, top_k_count)

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")
FIG_DIR.mkdir(exist_ok=True)

# ================= 1. 과적합 그래프 =================
depths = list(range(1, 21))
train_scores, valid_scores = [], []
for d in depths:
    pipe = make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE))
    pipe.fit(X_train, y_train)
    train_scores.append(recall_precision_at_budget(y_train, pipe.predict_proba(X_train)[:, 1])[0])
    valid_scores.append(recall_precision_at_budget(y_valid, pipe.predict_proba(X_valid)[:, 1])[0])

best_i = int(np.argmax(valid_scores))
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(depths, train_scores, "o-", label="Train")
ax.plot(depths, valid_scores, "s-", label="Valid")
ax.axvline(depths[best_i], color="gray", ls="--", label=f"best valid depth = {depths[best_i]}")
ax.set_xlabel("DecisionTree max_depth")
ax.set_ylabel("Recall@10%")
ax.set_title("Overfitting check: DecisionTree depth vs Recall@10%")
ax.set_xticks(depths)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "overfit_tree_depth.png", dpi=120)
plt.close(fig)

print("=== 1. 결정 트리 깊이별 Recall@10% ===")
print(f"{'depth':>5}{'Train':>9}{'Valid':>9}{'차이':>8}")
for d, tr, va in zip(depths, train_scores, valid_scores):
    print(f"{d:>5}{tr:>9.4f}{va:>9.4f}{tr-va:>8.4f}")
print(f"Valid 가 가장 좋은 깊이: {depths[best_i]} (Valid {valid_scores[best_i]:.4f})")

# ================= 2. 임계값 그래프 (로지스틱 회귀) =================
lr = make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
lr.fit(X_train, y_train)
proba = lr.predict_proba(X_valid)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_valid, proba)

# 상위 10%(269개)를 고를 때의 경계 확률 = 269번째로 높은 확률
k = top_k_count(len(y_valid))
budget_thr = np.sort(proba)[::-1][k - 1]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(thresholds, precision[:-1], label="Precision")
ax.plot(thresholds, recall[:-1], label="Recall")
ax.axvline(0.5, color="gray", ls=":", label="default threshold 0.5")
ax.axvline(budget_thr, color="red", ls="--", label=f"top-10% cutoff = {budget_thr:.3f}")
ax.set_xlabel("Threshold (predicted pulsar probability)")
ax.set_ylabel("Score on Valid")
ax.set_title("LogisticRegression: precision / recall vs threshold (Valid)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "threshold_logreg.png", dpi=120)
plt.close(fig)

print("\n=== 2. 로지스틱 회귀 임계값별 정밀도·재현율 (Valid) ===")
print(f"{'임계값':>6}{'고른 개수':>10}{'Precision':>11}{'Recall':>9}")
for t in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, round(float(budget_thr), 3)]:
    picked = proba >= t
    n = int(picked.sum())
    tp = int((picked & (y_valid.values == 1)).sum())
    print(f"{t:>6}{n:>10}{tp/n if n else 0:>11.4f}{tp/y_valid.sum():>9.4f}")
print(f"(상위 10% = {k}개를 고르는 경계 확률은 {budget_thr:.3f})")
print(f"\n그래프 저장: {FIG_DIR}")
