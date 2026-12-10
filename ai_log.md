# AI 작업 기록

| 시각 | 요청 요약 | 내 예상 | 결과 | 내가 확인·수정한 것 |
| --- | --- | --- | --- | --- |
| 1차시 | 데이터 크기·열·정답 비율 확인 | 17,898행, 9열, 펄서 1,639개(9.16%), 결측 0 | | |
| 2차시 | 분할·전처리·탐색 그래프 2개 | (학생 작성) | Train 12,528 / Valid 2,685 / Test 2,685, 모두 펄서 9.16% (`src/02_split.py`). IQR 이상치 중 펄서 비율 높음(Profile_mean 92.3%) → 이상치 삭제 안 함 (`src/03_eda.py`) | |
| 3차시 (학습 전 기록) | 기준선 2개 + 모델 4개 Valid 비교 | 사람 규칙: Profile_kurtosis 큰 순으로 상위 10% 선정. 모델 예상 순위(Valid Recall@10%): XGB > RF > LR > DT | LR 0.9065 > RF 0.8984 > XGB 0.8821 > 사람규칙 0.8699 > DT 0.8008 > 무작위 0.1098 (`src/04_train_compare.py`, scoreboard.csv). **예상 빗나감**: LR 1등, 차이는 펄서 2~6개 | |
| 4차시 | 과적합 그래프·임계값·최종 후보 | (학생 작성) | DT 깊이 4에서 Valid 최고 0.8902, 깊이 20은 Train 1.0 / Valid 0.7886 (`src/05_overfit_threshold.py`). Train 5겹 CV: LR 0.902±0.013, RF 0.898±0.011, XGB 0.890±0.008, DT 0.821±0.012 (`src/06_final_candidate.py`) | |

## 검증 기록

### 1. 열 순서 확인 (1차시)
- 출처: UCI 데이터 zip 안의 Readme.txt 51~58행 (UCI 데이터셋 372, HTRU2)
- UCI 순서: 1 Mean → 2 Std → 3 **Excess kurtosis** → 4 **Skewness** (Profile), 5~8 같은 순서 (DM-SNR), 마지막이 class
- 결론: CLAUDE.md 열 순서(kurtosis가 skewness보다 먼저)가 맞다. 보고서 2장 표는 skewness가 먼저 적혀 있으므로 **보고서 표를 고쳐야 한다.**
- 추가 발견: HTRU_2.csv는 줄바꿈 문자가 CR(옛 Mac 방식)이라 메모장·`wc -l`에서는 한 줄로 보일 수 있다. CR 기준으로 세면 17,898줄.

### 2. 최종 모델 선택 이유 3줄 (4차시) — AI 초안, 학생이 자기 말로 고쳐 쓸 것
1. **로지스틱 회귀**를 최종 후보로 고른다. Valid Recall@10%가 0.9065로 1등이고(`src/04_train_compare.py`), Train 5겹 교차검증 평균도 0.902로 1등이다(`src/06_final_candidate.py`).
2. RF(0.898)와의 차이는 교차검증 표준편차(약 0.012)보다 작아서 "확실히 더 좋다"고 할 수는 없다. 성능이 비슷하면 더 단순하고 계수로 설명할 수 있는 모델을 고른다.
3. 결정 트리는 깊어질수록 Train만 오르고 Valid는 떨어지는 과적합을 보였다(`figures/overfit_tree_depth.png`). LR은 Train·Valid 점수가 비슷해 과적합 신호가 없다.

### 3. 4차시 해석 메모 (확인할 거리)
- LR 순열 중요도는 Profile_kurtosis 하나가 0.84로 압도적이다(`src/06_final_candidate.py`). 사람 규칙(kurtosis 하나만 사용)이 0.8699로 강했던 이유와 같고, 모델이 더한 것은 펄서 9개(214 → 223)이다.
- Profile_skewness는 class와 양(+)의 상관(0.71)인데 LR 계수는 음수(−2.92)이다. kurtosis와 상관이 0.95라서 두 열이 정보를 나눠 가졌기 때문이다(다중공선성). "계수 부호 = 열의 의미"로 해석하면 안 되는 예이다.
- 임계값: 기본값 0.5로 자르면 211개만 골라 Recall 0.817이다. 예산 269개를 다 쓰려면 경계 확률을 약 0.10까지 낮춰야 한다(`src/05_overfit_threshold.py`, `figures/threshold_logreg.png`).
