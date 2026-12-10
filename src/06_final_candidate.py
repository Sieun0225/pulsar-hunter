# 06_final_candidate.py
# 목적 1: Valid 에서 1~3등 차이가 펄서 몇 개뿐이라 '우연'일 수 있다.
#         Train 만 5조각으로 나눠 번갈아 검사하는 교차검증으로 4개 모델의 Recall@10% 평균과 흔들림을 본다.
# 목적 2: 최종 후보(로지스틱 회귀)가 어떤 열을 보고 판단했는지 확인한다.
#         - 순열 중요도: Valid 에서 한 열의 값을 마구 섞었을 때 Recall@10% 가 얼마나 떨어지는가
#         - 계수: 표준화된 열 1 단위가 펄서 가능성을 얼마나 올리거나 내리는가
# Test 는 읽지 않는다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEATURES, FIG_DIR, RANDOM_STATE, load_split,  # noqa: E402
                    make_pipeline, recall_precision_at_budget)

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")


def recall_at_10_scorer(estimator, X, y):
    """sklearn 이 부를 수 있는 형태의 Recall@10% 채점 함수."""
    return recall_precision_at_budget(y, estimator.predict_proba(X)[:, 1])[0]


# ================= 1. Train 5겹 교차검증 =================
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("=== 1. Train 5겹 교차검증 Recall@10% ===")
print(f"{'모델':<20}{'평균':>8}{'표준편차':>10}   5조각 점수")

# 사람 규칙도 같은 5조각에서 잰다. 학습이 없으므로 각 검사 조각의 Profile_kurtosis 를 그대로 점수로 쓴다.
human = np.array([
    recall_precision_at_budget(y_train.iloc[te], X_train["Profile_kurtosis"].iloc[te])[0]
    for _, te in cv.split(X_train, y_train)
])
print(f"{'HumanRule(kurtosis)':<20}{human.mean():>8.4f}{human.std():>10.4f}   {np.round(human, 3)}")

for name, model in models.items():
    s = cross_val_score(make_pipeline(model), X_train, y_train, cv=cv, scoring=recall_at_10_scorer)
    print(f"{name:<20}{s.mean():>8.4f}{s.std():>10.4f}   {np.round(s, 3)}")

# ================= 2. 최종 후보가 본 열 =================
lr = make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
lr.fit(X_train, y_train)

pi = permutation_importance(lr, X_valid, y_valid, scoring=recall_at_10_scorer,
                            n_repeats=20, random_state=RANDOM_STATE)
imp = pd.DataFrame({
    "순열중요도_평균": pi.importances_mean,
    "순열중요도_표준편차": pi.importances_std,
    "LR계수": lr.named_steps["model"].coef_[0],
}, index=FEATURES).sort_values("순열중요도_평균", ascending=False)

print("\n=== 2. 로지스틱 회귀가 본 열 (Valid 순열 중요도, Recall@10% 감소량) ===")
print(imp.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
order = imp.index[::-1]
axes[0].barh(order, imp.loc[order, "순열중요도_평균"], xerr=imp.loc[order, "순열중요도_표준편차"])
axes[0].set_title("Permutation importance on Valid\n(drop in Recall@10% when column is shuffled)")
axes[1].barh(order, imp.loc[order, "LR계수"],
             color=["tab:red" if c < 0 else "tab:blue" for c in imp.loc[order, "LR계수"]])
axes[1].axvline(0, color="black", lw=0.8)
axes[1].set_title("LogisticRegression coefficients (standardized)\nblue = raises pulsar score, red = lowers")
fig.tight_layout()
fig.savefig(FIG_DIR / "importance_logreg.png", dpi=120)
plt.close(fig)
print(f"\n그래프 저장: {FIG_DIR / 'importance_logreg.png'}")
