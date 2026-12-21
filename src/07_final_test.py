# 07_final_test.py
# 목적: '최종 판정'. Valid 에서 고른 로지스틱 회귀가 처음 보는 Test 에서도 통하는지 딱 한 번 확인한다.
# - 모델은 지금까지와 같은 설정, Train 으로만 학습한다. 다시 고르거나 설정을 바꾸지 않는다.
# - 비교 대상: 사람 규칙(Profile_kurtosis 큰 순), 무작위(기대값 = K × 펄서 비율)
# - test.csv 는 이 파일에서만 읽는다. (다른 코드에서 읽으면 common.load_split 이 오류를 낸다)
# - final_test.csv 가 이미 있으면 '재현 확인 모드'로 돈다:
#   같은 방법으로 다시 계산해서 저장된 값과 같은지만 출력하고, 파일은 아무것도 바꾸지 않는다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA_DIR, FEATURES, FIG_DIR, PROJECT_DIR, RANDOM_STATE,  # noqa: E402
                    TARGET, load_split, log_score, make_pipeline,
                    recall_precision_at_budget, top_k_count)

OUT_PATH = PROJECT_DIR / "final_test.csv"
REPRODUCE = OUT_PATH.exists()   # True 이면 재현 확인 모드

# ---- 1. 최종 모델: Train 으로만 학습 ----
X_train, y_train = load_split("train")
model = make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
model.fit(X_train, y_train)

# ---- 2. Test 를 읽는다 (CLAUDE.md: '최종 판정' 요청으로 이 파일에서만 허용) ----
test = pd.read_csv(DATA_DIR / "test.csv")
X_test, y_test = test[FEATURES], test[TARGET]
n = len(y_test)
n_pulsar = int(y_test.sum())
k = top_k_count(n)

# ---- 3. 세 방법 채점 ----
rows = []
lr_scores = model.predict_proba(X_test)[:, 1]
r, p, _, h = recall_precision_at_budget(y_test, lr_scores)
rows.append(("LogisticRegression", h, r, p, "Train 으로만 학습"))

r, p, _, h = recall_precision_at_budget(y_test, X_test["Profile_kurtosis"])
rows.append(("Baseline_HumanRule", h, r, p, "Profile_kurtosis 큰 순"))

# 무작위로 K개를 고르면 평균적으로 K × 펄서 비율 개를 찾는다 (기대값).
exp_hits = k * n_pulsar / n
rows.append(("Baseline_Random(기대값)", exp_hits, exp_hits / n_pulsar, exp_hits / k, "K × 펄서 비율"))

result = pd.DataFrame(rows, columns=["method", "pulsars_found", "recall_at_10", "precision_at_10", "note"])
result.insert(1, "k_reviewed", k)
result.insert(1, "test_pulsars", n_pulsar)
result.insert(1, "test_rows", n)

if REPRODUCE:
    # 저장된 값과 새로 계산한 값을 소수 넷째 자리까지 비교한다.
    saved = pd.read_csv(OUT_PATH)
    cols = ["pulsars_found", "recall_at_10", "precision_at_10"]
    same = np.allclose(saved[cols].values, result[cols].round(4).values, atol=1e-4)
    print("=== 재현 확인 모드 (final_test.csv 가 이미 있음, 파일은 바꾸지 않음) ===")
    print(f"{'방법':<24}{'저장된 Recall':>14}{'다시 계산':>11}{'찾은 펄서(저장/다시)':>22}")
    for (_, s_row), (_, n_row) in zip(saved.iterrows(), result.iterrows()):
        print(f"{n_row['method']:<24}{s_row['recall_at_10']:>14.4f}{n_row['recall_at_10']:>11.4f}"
              f"{s_row['pulsars_found']:>14.1f} / {n_row['pulsars_found']:.1f}")
    print(f"\n결과: {'모두 같음 → 재현 성공' if same else '다름 → 확인 필요'}")
    sys.exit(0 if same else 1)

result.to_csv(OUT_PATH, index=False, float_format="%.4f")
for m, h, r, p, note in rows:
    log_score(m, "test", r, p, k, round(h, 1), note)

# ---- 4. 혼동행렬 (상위 K개 = '검토 O') ----
order = np.argsort(-lr_scores, kind="stable")
reviewed = np.zeros(n, dtype=bool)
reviewed[order[:k]] = True
actual = y_test.values == 1
tp = int((reviewed & actual).sum())      # 검토 O, 진짜 펄서
fp = int((reviewed & ~actual).sum())     # 검토 O, 가짜
fn = int((~reviewed & actual).sum())     # 검토 X, 진짜 펄서 (놓친 것)
tn = int((~reviewed & ~actual).sum())    # 검토 X, 가짜
cm = np.array([[tp, fn], [fp, tn]])

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["Reviewed (top K)", "Not reviewed"])
ax.set_yticks([0, 1], ["Pulsar (1)", "Non-pulsar (0)"])
ax.set_title(f"Test confusion matrix: LogisticRegression, K = {k}")
fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
fig.savefig(FIG_DIR / "confusion_test.png", dpi=120)
plt.close(fig)

# ---- 5. 출력 ----
print(f"Test: {n:,}개 중 펄서 {n_pulsar}개 ({n_pulsar / n:.4f}), 검토 예산 K = {k}개\n")
print(f"{'방법':<24}{'찾은 펄서':>10}{'Recall@10%':>12}{'Precision@10%':>15}")
for m, h, r, p, _ in rows:
    print(f"{m:<24}{h:>10.1f}{r:>12.4f}{p:>15.4f}")
print("\n=== 혼동행렬 (로지스틱 회귀, 상위 K개 = 검토 O) ===")
print(f"                검토 O   검토 X")
print(f"진짜 펄서      TP={tp:<5} FN={fn}")
print(f"가짜           FP={fp:<5} TN={tn}")
print(f"손계산 확인: TP ÷ (TP + FN) = {tp} ÷ {tp + fn} = {tp / (tp + fn):.4f}")
print(f"\n저장: {OUT_PATH.name}, figures/confusion_test.png, scoreboard.csv (3줄)")
