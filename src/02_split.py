# 02_split.py
# 목적: 원본을 Train(70%) / Valid(15%) / Test(15%) 로 한 번만 나눠 저장한다.
# - 층화(stratify): 세 묶음 모두 펄서 비율이 약 9.16% 로 같게 나눈다.
# - Test 는 저장만 하고 이 프로젝트에서 '최종 판정' 전까지 다시 열지 않는다.
# - 이 스크립트 이후로는 data/raw/ 원본을 분석에 쓰지 않는다.

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, FEATURES, RANDOM_STATE, TARGET  # noqa: E402

out_paths = [DATA_DIR / f"{n}.csv" for n in ("train", "valid", "test")]
if any(p.exists() for p in out_paths):
    # 다시 실행해서 분할이 바뀌는 사고를 막는다.
    sys.exit("이미 분할 파일이 있습니다. 다시 나누려면 data/train.csv, valid.csv, test.csv 를 직접 지우세요.")

raw = pd.read_csv(DATA_DIR / "raw" / "HTRU_2.csv", header=None, names=FEATURES + [TARGET])

# 1단계: 70% Train, 나머지 30% 를 따로 뗀다.
train, rest = train_test_split(raw, test_size=0.30, stratify=raw[TARGET], random_state=RANDOM_STATE)
# 2단계: 나머지 30% 를 반으로 나눠 Valid 15%, Test 15%.
valid, test = train_test_split(rest, test_size=0.50, stratify=rest[TARGET], random_state=RANDOM_STATE)

for name, part in (("train", train), ("valid", valid), ("test", test)):
    part.to_csv(DATA_DIR / f"{name}.csv", index=False)

# 확인 출력: 개수와 펄서 비율만 보여 준다 (Test 의 내용은 보지 않음).
print(f"{'묶음':<6}{'행 수':>8}{'펄서 수':>8}{'펄서 비율(%)':>14}")
for name, part in (("train", train), ("valid", valid), ("test", test)):
    print(f"{name:<6}{len(part):>8,}{int(part[TARGET].sum()):>8}{part[TARGET].mean()*100:>14.2f}")
print(f"합계  {len(train)+len(valid)+len(test):>8,}")
