## 요약

1. 펄서 후보 중 상위 10%만 사람이 검토할 수 있을 때, 실제 펄서를 최대한 많이 검토 대상에 넣는 순위 모델을 만들었다.
2. 데이터는 HTRU2 펄서 후보 17,898개(펄서 9.16%)이고, Train 70% / Valid 15% / Test 15%로 나눴다.
3. 모델 4개 중 Valid에서 1등인 로지스틱 회귀를 골랐다. 2등 랜덤 포레스트와 점수가 사실상 같아서 더 단순한 쪽을 택했다.
4. Test에서 펄서 246개 중 224개를 상위 269개 안에 넣었다(Recall@10% 0.9106). 무작위의 약 9.1배이고, 사람 규칙(Profile_kurtosis 순)보다 10개 더 찾았다.
5. 검토자는 모델이 매긴 펄서 확률 순서대로 상위 10%만 보면 실제 펄서 10개 중 약 9개를 확인할 수 있다.

---

## 2. 데이터

| 항목 | 값 |
| --- | --- |
| 출처 · 라이선스 | UCI Machine Learning Repository, 데이터셋 372 "HTRU2" (R. J. Lyon 외, 2016) · CC BY 4.0 |
| 행 수 / 열 수 | 17,898행 / 9열 (특성 8개 + 정답 1개) |
| 정답(양성 클래스) 비율 | 펄서 1,639개, 9.16% |
| Train / Valid / Test 나눈 방법 | 70% / 15% / 15% (12,528 / 2,685 / 2,685개). 세 묶음의 펄서 비율이 같도록 층화 분할, `random_state=42` |

**주요 열의 뜻.** 한 행은 망원경이 찾은 펄서 후보 신호 1개이다. 열 8개는 두 가지 곡선을 요약한 통계이고, 단위가 없는 통계량이다.
- Profile_mean, Profile_stdev, Profile_kurtosis, Profile_skewness: 신호를 주기마다 겹쳐 그린 펄스 모양의 평균·표준편차·첨도(뾰족한 정도)·왜도(한쪽으로 치우친 정도)
- DM_mean, DM_stdev, DM_kurtosis, DM_skewness: DM-SNR 곡선(전파가 우주 공간을 지나며 늦어지는 정도에 따른 신호 세기)의 같은 4가지 통계
- 열 순서는 UCI Readme.txt 51~58행과 대조했다. 첨도(kurtosis)가 왜도(skewness)보다 먼저 나온다.

**결측·이상치 처리.**
- 결측치는 모든 열에서 0개였고, 완전히 똑같은 행도 0개였다 (`src/01_check_data.py`).
- 그래도 전처리에 "빈칸이면 Train 중앙값으로 채우기"를 넣었다. 나중에 새 데이터에 빈칸이 생겨도 멈추지 않게 하려는 안전장치이다.
- 이상치는 지우지 않았다. IQR 기준 이상치 가운데 펄서 비율이 Profile_mean 92.3%, Profile_kurtosis 85.2%였다. 전체 펄서 비율은 9.16%이다 (`src/03_eda.py`). 이 데이터에서 이상치는 잘못된 값이 아니라 찾으려는 펄서 자체이다.
- 파생 열은 만들지 않았다.

**데이터 누수를 막은 방법.**
- 전처리(중앙값 채우기, 표준화)를 모델과 같은 Pipeline에 넣었다. 그래서 중앙값·평균·표준편차는 Train에서만 계산된다 (`src/common.py`).
- Test는 분할 직후 저장만 하고, 최종 판정 때 딱 한 번 읽었다. 코드에서도 Test를 읽으면 오류가 나게 막았고, 최종 판정 코드(`src/07_final_test.py`)에서만 읽도록 허용했다 (`src/common.py`의 `load_split`).
- 8개 특성은 모두 사람이 판정하기 전에 신호 자체에서 계산한 값이라, 판정한 뒤에야 알 수 있는 열은 없다.

**탐색 그래프 2개** (Train만 사용, `src/03_eda.py`)
- 그래프 ① `figures/eda1_boxplot_by_class.png`: 펄서는 Profile_mean이 낮고, Profile_kurtosis·skewness와 DM_mean·stdev가 높다. 특히 Profile_kurtosis는 펄서와 비펄서의 상자가 거의 겹치지 않는다.
- 그래프 ② `figures/eda2_correlation.png`: 정답과 상관이 가장 큰 열은 Profile_kurtosis(0.79)이다. Profile_kurtosis와 Profile_skewness는 서로 0.95로, 거의 같은 정보를 담고 있다.

![그래프 ① 클래스별 분포](figures/eda1_boxplot_by_class.png)

![그래프 ② 상관계수](figures/eda2_correlation.png)

---

## 3. 기준선과 모델 비교

**사람 규칙: Profile_kurtosis가 큰 순서로 상위 10%를 고른다.**
이유: 펄서 신호는 짧고 뾰족한 펄스가 반복되므로, 겹쳐 그린 펄스 모양의 첨도(뾰족한 정도)가 클 것이라고 생각했다. 학습 전에 정해서 ai_log.md에 기록했다.

![순위표 막대그래프 (Valid Recall@10%, 회색 = 기준선, `src/04_train_compare.py`)](figures/scoreboard_bar.png)

**Valid 성적** (검토 269개 = 상위 10%, Valid 펄서 246개. 정밀도는 상위 269개 기준. 숫자는 `src/04_train_compare.py`, `src/08_report_numbers.py`)

| 순위 | 모델 | 내 예상 순위 | 정밀도 | AUC | 1순위 지표 (Recall@10%) |
| --- | --- | --- | ---: | ---: | ---: |
| - | 아무것도 안 함 | - | 계산 불가 (고른 것 0개) | - | 0.0000 |
| 6 | 무작위 | - | 0.1004 | 0.5129 | 0.1098 |
| 4 | 사람 규칙 (kurtosis) | - | 0.7955 | **0.9735** | 0.8699 |
| 1 | 로지스틱 회귀 | 3 | **0.8290** | 0.9706 | **0.9065** |
| 2 | 랜덤 포레스트 | 2 | 0.8216 | 0.9645 | 0.8984 |
| 3 | XGBoost | 1 | 0.8067 | 0.9680 | 0.8821 |
| 5 | 결정 트리 | 4 | 0.7323 | 0.8904 | 0.8008 |

- 결정 트리는 깊이 제한이 없는 기본값으로 비교했다. 깊이를 4로 줄이면 0.890까지 오르지만, 깊이 4는 Valid를 보고 고른 값이다. 그래서 순위표에는 올리지 않고 4장의 과적합 실험에서 따로 보였다.
- AUC는 사람 규칙이 0.9735로 가장 높다. 순위 전체로 보면 kurtosis 하나가 모델보다 약간 낫지만, 실제로 검토하는 상위 10% 안에서는 로지스틱 회귀가 펄서를 9개 더 넣었다.
- Train을 5조각으로 나눠 같은 비교를 반복해도 순위는 같았다 (`src/06_final_candidate.py`). 평균은 로지스틱 회귀 0.902, 랜덤 포레스트 0.898, XGBoost 0.890, 사람 규칙 0.869, 결정 트리 0.821이다.

| 조각 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 로지스틱 회귀 − 사람 규칙 | +0.022 | +0.035 | +0.039 | +0.022 | +0.048 |
| 로지스틱 회귀 − 랜덤 포레스트 | 0 | 0 | +0.004 | +0.013 | +0.004 |

- 로지스틱 회귀는 5조각 모두에서 사람 규칙을 이겼다. 랜덤 포레스트와는 차이가 0~0.013이라 사실상 같다.

**예상과 결과가 가장 달랐던 모델.** XGBoost를 1등, 로지스틱 회귀를 3등으로 예상했는데 결과는 반대였다. 8개 열 중 Profile_kurtosis 하나가 거의 모든 것을 설명해서, 복잡한 모델이 더 찾아낼 패턴이 별로 남아 있지 않았다. 로지스틱 회귀에서 이 열을 섞으면 Recall@10%가 0.84 떨어지고, 다른 열은 0.1 이하로 떨어진다 (`src/06_final_candidate.py`, `figures/importance_logreg.png`).

---

## 4. 평가

**과적합 실험: 결정 트리의 깊이(max_depth)를 1~20으로 바꿈** (`src/05_overfit_threshold.py`, `figures/overfit_tree_depth.png`)
- 깊이 4에서 Valid가 가장 높았다 (Train 0.898, Valid 0.890).
- 깊이를 키울수록 Train은 계속 올라 깊이 18부터 1.0이 되지만, Valid는 떨어져 깊이 20에서 0.789가 된다. Train 문제를 외워 버려서 새 데이터에는 약해지는 과적합이다.
- 기본값 결정 트리(깊이 제한 없음)가 사람 규칙보다도 낮았던 이유가 이것이다.

![과적합 그래프](figures/overfit_tree_depth.png)

**혼동행렬과 임계값** (`src/05_overfit_threshold.py`, `figures/threshold_logreg.png`)
- 기본 임계값 0.5로 자르면 Valid에서 211개만 고른다 (재현율 0.817). 검토 예산 269개 중 58개가 남는다.
- 검토 개수(K = 269)가 정해져 있으므로 임계값을 따로 고르지 않고 **"펄서 확률이 높은 순서로 269개"**를 고른다. 이렇게 자르면 Valid에서 임계값은 자동으로 약 0.10이 된다.

**예산 K 안의 성적** (Test, `src/07_final_test.py`, `figures/confusion_test.png`)

| | 검토함 (상위 269개) | 검토 안 함 |
| --- | ---: | ---: |
| 진짜 펄서 | TP 224 | FN 22 |
| 가짜 | FP 45 | TN 2,394 |

![Test 혼동행렬](figures/confusion_test.png)

- 상위 269개 중 실제 펄서는 224개이다. 무작위로 269개를 고르면 평균 24.6개이므로 **약 9.1배**이다.
- 사람 규칙은 같은 예산으로 214개를 찾았다.

**Test 결과 (한 번만 채점)**

| | Valid | Test |
| --- | ---: | ---: |
| 로지스틱 회귀 Recall@10% | 0.9065 (223개) | 0.9106 (224개) |
| 로지스틱 회귀 Precision@10% | 0.8290 | 0.8327 |
| 사람 규칙 Recall@10% | 0.8699 (214개) | 0.8699 (214개) |
| 모델 − 사람 규칙 | 펄서 9개 | 펄서 10개 |

- 사람 규칙이 Valid와 Test에서 똑같이 214개인 것은 우연이다. 두 묶음은 겹치는 행이 0개이고, 상위 269번째 후보의 kurtosis 값도 0.8427과 0.8909로 서로 다르다.
- Valid와 Test의 차이는 펄서 1개로 거의 없다. Valid에서 고른 모델이 처음 보는 데이터에서도 그대로 통했다.
- 최종 모델은 다시 학습하지 않고 Train으로만 학습한 그대로 썼다.

---

## 6. AI 활용과 검증

| 단계 | AI에게 맡긴 것 | 내가 직접 한 것 |
| --- | --- | --- |
| 전처리 | 분할 코드, 전처리 Pipeline, 탐색 그래프 2개, 이상치 개수 세기, 데이터 카드 초안 | 열 순서를 UCI 설명과 대조할 것을 요구, CSV 마지막 행 번호(17,898) 확인, 정답 누출 체크리스트 3개 확인, 이상치를 지우려던 생각을 근거를 보고 바꿈 |
| 모델 비교 | 기준선 2개와 모델 4개 학습, 순위표, 과적합·임계값 그래프, 교차검증 | 사람 규칙을 정함, 학습 전에 예상 순위를 기록, 사람 규칙에도 교차검증을 추가하게 함, 비교 방법을 조각별 차이로 바꿈, 최종 모델 선택 |
| 보고서 | 요약, 2·3·4·6장 초안, 숫자 정리 | 1·5·7장 작성 |

**검증한 숫자 3개**

| 숫자 | AI가 낸 값 | 내가 확인한 방법 | 일치 여부 |
| --- | --- | --- | --- |
| 1 | Test Recall@10% 0.9106 | 혼동행렬로 224 ÷ (224 + 22)를 직접 계산 | 일치 |
| 2 | 조각별 차이 (LR − 사람 규칙 +0.022~+0.048, LR − RF 0~0.013) | 교차검증 5조각 점수로 직접 다시 계산 | 일치 |
| 3 | 분할 개수 (12,528 / 2,685 / 2,685), Test 펄서 비율 0.0916 | 12,528 + 2,685 + 2,685 = 17,898, 246 ÷ 2,685 = 0.0916 직접 계산. 원본 CSV를 열어 마지막 행 번호 17,898 확인 | 일치 |

**AI가 틀렸거나 내가 고친 사례**
- AI는 로지스틱 회귀와 사람 규칙의 차이를 "평균 차이가 표준편차의 2.7배"로 설명했다. 두 방법은 같은 5조각에서 채점했으므로 조각별 차이를 보는 것이 더 정확하다. 그래서 비교 방법을 바꿨다. 결과적으로 5조각 모두에서 로지스틱 회귀가 이겼고(+0.022~+0.048), 랜덤 포레스트와는 사실상 같다(0~0.013)는 것이 더 분명해졌다.

---

## 참고문헌

- R. J. Lyon, B. W. Stappers, S. Cooper, J. M. Brooke, J. D. Knowles, "Fifty Years of Pulsar Candidate Selection: From simple filters to a new principled real-time classification approach", *Monthly Notices of the Royal Astronomical Society* 459(1), 2016.
- HTRU2 데이터셋, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/372/htru2 (CC BY 4.0)
- scikit-learn 문서 https://scikit-learn.org · XGBoost 문서 https://xgboost.readthedocs.io · pandas 문서 https://pandas.pydata.org · matplotlib 문서 https://matplotlib.org
- 사용한 AI 도구: Claude Code (모델 Claude Opus 5.5), 사용 기간 2026-12-08 ~ 2026-12-21

---

## 부록

**실행 환경**: Python 3.11.9, pandas 3.1.2, scikit-learn 1.9.0, xgboost 3.2.0, matplotlib 3.11.2 (`requirements.txt`)

**재현 방법**
```bash
pip install -r requirements.txt
python3 src/01_check_data.py        # 데이터 기본 점검
python3 src/02_split.py             # 분할 (이미 분할 파일이 있으면 멈춤)
python3 src/03_eda.py               # 탐색 그래프 2개
python3 src/04_train_compare.py     # 순위표와 막대그래프 (scoreboard.csv 의 같은 줄을 새 값으로 바꿈)
python3 src/05_overfit_threshold.py # 과적합·임계값 그래프
python3 src/06_final_candidate.py   # 교차검증, 특성 중요도
python3 src/07_final_test.py        # 최종 판정. final_test.csv 가 있으면 다시 계산해서 같은지만 확인
python3 src/08_report_numbers.py    # AUC, 틀린 사례
```

**첨부**: ai_log.md 전문, CLAUDE.md
