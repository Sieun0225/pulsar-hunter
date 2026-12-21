# 04_train_compare.py
# 목적: 기준선 2개 + 모델 4개를 Valid 에서 비교하고 scoreboard.csv 에 남긴다.
#   기준선 1. 무작위 선정   : 점수를 무작위로 주고 상위 10% 를 고른다.
#   기준선 2. 사람 규칙     : Profile_kurtosis 가 큰 순서로 상위 10% (학생이 직접 정함)
#   모델    : 로지스틱 회귀, 결정 트리, 랜덤 포레스트, XGBoost (모두 기본 설정 + random_state=42)
# 모델은 Train 으로만 학습하고, 점수는 Valid 에서만 잰다. Test 는 읽지 않는다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FIG_DIR, RANDOM_STATE, load_split, log_score, make_pipeline,  # noqa: E402
                    recall_precision_at_budget)

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")

results = []  # (이름, recall, precision, k, hits)

# ---- 기준선 1: 무작위 ----
rng = np.random.default_rng(RANDOM_STATE)
r, p, k, h = recall_precision_at_budget(y_valid, rng.random(len(y_valid)))
results.append(("Baseline_Random", r, p, k, h, "무작위 점수, seed=42"))

# ---- 기준선 2: 사람 규칙 (학습 없음, Valid 의 값을 그대로 점수로 사용) ----
r, p, k, h = recall_precision_at_budget(y_valid, X_valid["Profile_kurtosis"])
results.append(("Baseline_HumanRule", r, p, k, h, "Profile_kurtosis 큰 순"))

# ---- 모델 4개 ----
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
}
for name, model in models.items():
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)                       # 기준값·모델 모두 Train 에서만 학습
    scores = pipe.predict_proba(X_valid)[:, 1]       # 펄서일 확률 = 순위를 매길 점수
    r, p, k, h = recall_precision_at_budget(y_valid, scores)
    results.append((name, r, p, k, h, "기본 설정"))

# ---- 기록과 출력 ----
for name, r, p, k, h, note in results:
    log_score(name, "valid", r, p, k, h, note)

print(f"Valid: {len(y_valid):,}개 중 펄서 {int(y_valid.sum())}개, 검토 예산 k = {results[0][3]}개\n")
print(f"{'순위':<4}{'모델':<22}{'Recall@10%':>12}{'Precision@10%':>15}{'찾은 펄서':>10}")
for i, (name, r, p, k, h, _) in enumerate(sorted(results, key=lambda t: -t[1]), 1):
    print(f"{i:<4}{name:<22}{r:>12.4f}{p:>15.4f}{h:>10}")
print("\nscoreboard.csv 에 6줄 기록 완료 (같은 모델 줄이 있으면 새 값으로 바뀜)")

# ---- 순위표 막대그래프 ----
ranked = sorted(results, key=lambda t: t[1])            # 아래에서 위로 갈수록 높은 점수
names = [t[0] for t in ranked]
values = [t[1] for t in ranked]
colors = ["tab:gray" if n.startswith("Baseline") else "tab:blue" for n in names]
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.barh(names, values, color=colors)
for b, v, (_, _, _, _, h, _) in zip(bars, values, ranked):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.4f} ({h})", va="center")
ax.set_xlim(0, 1.1)
ax.set_xlabel("Recall@10% on Valid (pulsars found out of 246)")
ax.set_title("Scoreboard: top-10% review (gray = baselines)")
fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
fig.savefig(FIG_DIR / "scoreboard_bar.png", dpi=120)
plt.close(fig)
print("그래프 저장: figures/scoreboard_bar.png")
