# common.py
# 여러 스크립트가 같이 쓰는 도구 모음:
#   - 분할된 데이터 읽기 (test.csv 는 막아 둠)
#   - 전처리 Pipeline 만들기
#   - Recall@10%, Precision@10% 계산
#   - scoreboard.csv 에 한 줄 남기기

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
FIG_DIR = PROJECT_DIR / "figures"
SCOREBOARD_PATH = PROJECT_DIR / "scoreboard.csv"

RANDOM_STATE = 42          # CLAUDE.md 규칙: 무작위 결과를 항상 똑같이 재현하기 위해 고정
BUDGET = 0.10              # 검토 예산: 상위 10%
TARGET = "class"
FEATURES = [
    "Profile_mean", "Profile_stdev", "Profile_kurtosis", "Profile_skewness",
    "DM_mean", "DM_stdev", "DM_kurtosis", "DM_skewness",
]


def load_split(name):
    """data/train.csv 또는 data/valid.csv 를 읽어 (X, y) 로 돌려준다.
    test 는 '최종 판정' 전까지 읽으면 안 되므로 일부러 오류를 낸다."""
    if name not in ("train", "valid"):
        raise ValueError(f"'{name}' 은(는) 읽을 수 없습니다. test 는 최종 판정 때만 엽니다.")
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    return df[FEATURES], df[TARGET]


def make_preprocess():
    """전처리 단계 묶음.
    - SimpleImputer: 빈칸이 있으면 그 열의 중앙값으로 채운다 (지금 데이터엔 빈칸이 없지만 안전장치).
    - StandardScaler: 열마다 (값 - 평균) / 표준편차 로 바꿔 크기를 맞춘다.
    이 단계들은 모델과 함께 Pipeline 에 들어가므로, fit 할 때 '받은 데이터(=Train)'에서만
    중앙값·평균·표준편차를 계산한다. Valid 에는 Train 에서 구한 값을 그대로 적용만 한다."""
    return [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]


def make_pipeline(model):
    """전처리 + 모델을 한 Pipeline 으로 묶는다."""
    return Pipeline(make_preprocess() + [("model", model)])


def top_k_count(n):
    """n 개 중 검토할 개수 = 10% 를 올림한 값."""
    return math.ceil(n * BUDGET)


def recall_precision_at_budget(y_true, scores):
    """점수가 높은 순으로 상위 10% 를 고른 뒤
    - Recall@10%   : 전체 펄서 중 몇 % 를 그 안에 넣었는가
    - Precision@10%: 고른 것 중 몇 % 가 진짜 펄서인가
    를 계산한다."""
    y_true = np.asarray(y_true)
    k = top_k_count(len(y_true))
    # 점수가 같을 때도 순서가 매번 같도록 stable 정렬을 쓴다.
    order = np.argsort(-np.asarray(scores), kind="stable")
    picked = y_true[order[:k]]
    hits = picked.sum()
    return hits / y_true.sum(), hits / k, k, int(hits)


SCOREBOARD_HEADER = ["time", "model", "split", "recall_at_10", "precision_at_10",
                     "k_reviewed", "pulsars_found", "note"]


def log_score(model_name, split, recall, precision, k, hits, note=""):
    """scoreboard.csv 에 결과를 모델·묶음(split)마다 한 줄씩 남긴다.
    같은 모델·같은 묶음의 줄이 이미 있으면 그 줄을 새 결과로 바꾼다.
    그래서 스크립트를 여러 번 실행해도 같은 줄이 두 번 생기지 않는다."""
    rows = []
    if SCOREBOARD_PATH.exists():
        with open(SCOREBOARD_PATH, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if not (r["model"] == model_name and r["split"] == split)]
    rows.append(dict(zip(SCOREBOARD_HEADER, [
        datetime.now().strftime("%Y-%m-%d %H:%M"), model_name, split,
        f"{recall:.4f}", f"{precision:.4f}", k, hits, note])))
    with open(SCOREBOARD_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCOREBOARD_HEADER)
        w.writeheader()
        w.writerows(rows)
