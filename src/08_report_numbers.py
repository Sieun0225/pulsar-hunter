# 08_report_numbers.py
# 목적: 보고서 양식에 필요한 숫자 중 아직 없는 것을 Valid 로 계산한다. (Test 는 읽지 않는다)
#   1) 3장 표: 방법별 정밀도·재현율·F1·AUC
#      - 정밀도·재현율·F1 은 '점수 상위 269개(10%)를 검토한다'는 기준으로 잰다.
#      - AUC 는 순위 전체가 얼마나 잘 매겨졌는지 (0.5 = 무작위, 1.0 = 완벽)
#   2) 5장: 로지스틱 회귀가 틀린 사례 2건
#      - 가장 확신하고 놓친 펄서 1건 (FN), 가장 확신하고 잘못 고른 가짜 1건 (FP)

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEATURES, RANDOM_STATE, load_split, make_pipeline,  # noqa: E402
                    top_k_count)

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")
y = y_valid.values
k = top_k_count(len(y))


def at_k(scores):
    """상위 k개를 검토했을 때의 정밀도·재현율·F1, 그리고 AUC."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = y[order[:k]].sum()
    p, r = hits / k, hits / y.sum()
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1, roc_auc_score(y, scores), int(hits)


rows = []
# 아무것도 안 함: 하나도 검토하지 않는다 → 찾은 펄서 0개. 정밀도는 고른 게 없어 계산할 수 없다.
rows.append(("아무것도 안 함", np.nan, 0.0, np.nan, np.nan, 0))

rng = np.random.default_rng(RANDOM_STATE)
rows.append(("무작위", *at_k(rng.random(len(y)))))
rows.append(("사람 규칙 (kurtosis)", *at_k(X_valid["Profile_kurtosis"].values)))

models = {
    "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "결정 트리": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "랜덤 포레스트": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
}
lr_scores = None
for name, m in models.items():
    pipe = make_pipeline(m).fit(X_train, y_train)
    s = pipe.predict_proba(X_valid)[:, 1]
    if name == "로지스틱 회귀":
        lr_scores = s
    rows.append((name, *at_k(s)))

table = pd.DataFrame(rows, columns=["방법", "정밀도@10%", "재현율@10%", "F1@10%", "AUC", "찾은 펄서"])
print(f"=== 1. Valid 성적 (검토 {k}개, 펄서 {int(y.sum())}개) ===")
print(table.round(4).to_string(index=False))

# ---- 2. 틀린 사례 2건 ----
order = np.argsort(-lr_scores, kind="stable")
reviewed = np.zeros(len(y), dtype=bool)
reviewed[order[:k]] = True
rank = np.empty(len(y), dtype=int)
rank[order] = np.arange(1, len(y) + 1)          # 1등 = 가장 펄서 같다고 본 후보

fn_idx = np.where(~reviewed & (y == 1))[0]       # 놓친 펄서
fp_idx = np.where(reviewed & (y == 0))[0]        # 잘못 고른 가짜
worst_fn = fn_idx[np.argmin(lr_scores[fn_idx])]  # 놓친 펄서 중 점수가 가장 낮은 것
worst_fp = fp_idx[np.argmax(lr_scores[fp_idx])]  # 가짜 중 점수가 가장 높은 것

med = X_train.assign(c=y_train).groupby("c")[FEATURES].median().T
med.columns = ["비펄서 중앙값(Train)", "펄서 중앙값(Train)"]

print(f"\n=== 2. 로지스틱 회귀가 틀린 사례 (Valid: 놓친 펄서 {len(fn_idx)}개, 잘못 고른 가짜 {len(fp_idx)}개) ===")
for title, i in (("사례 A: 놓친 펄서 (FN)", worst_fn), ("사례 B: 잘못 고른 가짜 (FP)", worst_fp)):
    print(f"\n{title} | Valid 행 번호 {i}, 펄서 확률 {lr_scores[i]:.4f}, 순위 {rank[i]:,}등 / {len(y):,}")
    case = med.copy()
    case.insert(0, "이 후보", X_valid.iloc[i].values)
    print(case.round(3).to_string())
