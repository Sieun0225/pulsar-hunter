# 01_check_data.py
# 목적: 원본 데이터의 기본 정보(크기, 열, 결측치, 정답 비율, 중복, 요약 통계)를 확인한다.
# 주의: 데이터를 나누거나 바꾸지 않는다. 화면에 출력만 하고 파일은 만들지 않는다.

from pathlib import Path

import pandas as pd

# 이 파일(src/) 기준으로 프로젝트 폴더를 찾는다. 어디서 실행해도 같은 파일을 읽게 하기 위함.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "HTRU_2.csv"

# CSV에 헤더(열 이름 줄)가 없으므로 CLAUDE.md에 적힌 순서대로 이름을 붙인다.
# (UCI Readme 확인 결과: kurtosis가 skewness보다 먼저 나온다.)
COLUMNS = [
    "Profile_mean", "Profile_stdev", "Profile_kurtosis", "Profile_skewness",
    "DM_mean", "DM_stdev", "DM_kurtosis", "DM_skewness", "class",
]

df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)

# 표가 잘리지 않고 한눈에 보이도록 출력 폭을 넓힌다.
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

print("=== 1. 행 수, 열 수 ===")
print(f"행: {df.shape[0]:,}개, 열: {df.shape[1]}개")

print("\n=== 2. 열 이름과 자료형 ===")
print(df.dtypes.to_string())

print("\n=== 3. 열별 결측치 개수 ===")
print(df.isna().sum().to_string())

print("\n=== 4. class 별 개수와 비율 ===")
counts = df["class"].value_counts().sort_index()
ratios = df["class"].value_counts(normalize=True).sort_index() * 100
print(pd.DataFrame({"개수": counts, "비율(%)": ratios.round(2)}).to_string())

print("\n=== 5. 완전히 똑같은 행(중복)의 개수 ===")
# 첫 번째 등장은 빼고, 그 뒤에 다시 나온 행만 센다.
print(f"중복 행: {df.duplicated().sum()}개")

print("\n=== 6. 각 열의 요약 통계 (describe) ===")
print(df.describe().round(3).to_string())
