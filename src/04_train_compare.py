# 04_train_compare.py
# 목적: 기준선 2개 + 모델 4개를 Valid 에서 비교하고 scoreboard.csv 에 남긴다.
#   기준선 1. 무작위 선정   : 점수를 무작위로 주고 상위 10% 를 고른다.
#   기준선 2. 사람 규칙     : Profile_kurtosis 가 큰 순서로 상위 10% (학생이 직접 정함)
#   모델    : 로지스틱 회귀, 결정 트리, 랜덤 포레스트, XGBoost (모두 기본 설정 + random_state=42)
# 모델은 Train 으로만 학습하고, 점수는 Valid 에서만 잰다. Test 는 읽지 않는다.

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RANDOM_STATE, load_split, log_score, make_pipeline,  # noqa: E402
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
print("\nscoreboard.csv 에 6줄 기록 완료")
