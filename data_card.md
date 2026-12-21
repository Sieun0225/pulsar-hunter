# 데이터 카드 — HTRU2 펄서 후보

## 1. 출처

- UCI Machine Learning Repository, 데이터셋 372 "HTRU2" (R. J. Lyon 외, 2016)
- 고해상도 우주 전파 관측(HTRU) 남반구 탐사에서 나온 **펄서 후보 신호**를 요약한 표
- 원본 파일: `data/raw/HTRU_2.csv` (헤더 없음, 줄바꿈 문자 CR)

## 2. 한 행의 의미

- 한 행 = 망원경이 찾은 **펄서 후보 신호 1개**
- 정답 `class`: 1 = 사람이 확인한 진짜 펄서, 0 = 잡음·전파 간섭 등 가짜

## 3. 열 설명 (UCI Readme.txt 51~58행과 대조 완료)

| 열                                         | 뜻                                                                  |
| ------------------------------------------ | ------------------------------------------------------------------- |
| Profile_mean / stdev / kurtosis / skewness | 접힌 펄스 프로파일(integrated profile)의 평균·표준편차·첨도·왜도    |
| DM_mean / stdev / kurtosis / skewness      | DM-SNR 곡선(분산 측정값별 신호 대 잡음비)의 평균·표준편차·첨도·왜도 |
| class                                      | 정답 (0/1)                                                          |

## 4. 크기와 분할 (`src/02_split.py`)

| 묶음  |  행 수 | 펄서 수 | 펄서 비율 |
| ----- | -----: | ------: | --------: |
| Train | 12,528 |   1,147 |     9.16% |
| Valid |  2,685 |     246 |     9.16% |
| Test  |  2,685 |     246 |     9.16% |
| 합계  | 17,898 |   1,639 |     9.16% |

- 층화 분할, `random_state=42`. Test는 '최종 판정' 전까지 열지 않는다.
- 상위 10% 검토 예산 = Valid 2,685개 중 **269개** (`src/common.py`의 `top_k_count`).

## 5. 품질 점검

- 결측치: 모든 열 0개 (`src/01_check_data.py`). 그래도 Pipeline에 중앙값 채우기를 안전장치로 둠.
- 중복 행: 0개 (`src/01_check_data.py`).
- **이상치: 지우지 않는다.** IQR 기준 이상치 가운데 펄서 비율이 Profile_mean 92.3%, Profile_kurtosis 85.2%였다. 전체 펄서 비율은 9.2%이다 (`src/03_eda.py`). 이 데이터에서는 이상치가 곧 찾으려는 신호이다.

## 6. 전처리 (`src/common.py`의 `make_preprocess`)

1. `SimpleImputer(median)`: 빈칸을 Train 중앙값으로 채운다.
2. `StandardScaler`: Train 평균·표준편차로 크기를 맞춘다.

- 모델과 같은 Pipeline에 넣으므로 기준값은 `fit(Train)` 때만 계산된다.

## 7. 탐색 결과 (Train만 사용, `src/03_eda.py`)

- `figures/eda1_boxplot_by_class.png`: 펄서는 Profile_mean이 낮고 Profile_kurtosis·skewness, DM_mean·stdev가 높다.
- `figures/eda2_correlation.png`: class와 상관이 가장 큰 열은 Profile_kurtosis(0.79), Profile_skewness(0.71), Profile_mean(−0.67)이다. Profile_kurtosis와 Profile_skewness는 서로 0.95로 거의 같은 정보이다.

## 8. 정답 누출(leakage) 점검 — 학생 확인 항목

- [ ] 8개 특성 중 '사람이 판정한 뒤에야 알 수 있는' 열이 있는가?
- [ ] class와 상관이 1에 가까워 정답을 그대로 베낀 듯한 열이 있는가? (가장 큰 값 0.79)
- [ ] 전처리 기준값이 Train에서만 나왔는가? (`make_pipeline(...).fit(X_train, ...)`만 쓰는지 확인)

## 9. 한계

- 한 탐사(남반구, 한 시기)의 데이터라 다른 망원경 데이터에도 그대로 통한다고 볼 수 없다.
- 후보를 8개 요약 통계로 줄인 표이므로 원래 신호의 모양 정보는 일부 사라졌다.
