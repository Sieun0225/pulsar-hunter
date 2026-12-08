# 프로젝트 규칙

## 목표
- 질문: 검토 예산이 상위 10%로 제한될 때, 실제 펄서를 최대한 많이 검토 대상에 넣는 순위 모델을 만든다.
- 1순위 지표: Recall@10% / 보조 지표: Precision@10%
- 기준선: 무작위 선정, 사람 규칙(내가 직접 정함)
- 모델: 로지스틱 회귀, 결정 트리, 랜덤 포레스트, XGBoost (이 4개 외에는 추가하지 않는다)

## 데이터
- 원본: data/raw/HTRU_2.csv (헤더 없음, 9열)
- 열 이름(순서대로): Profile_mean, Profile_stdev, Profile_kurtosis, Profile_skewness,
  DM_mean, DM_stdev, DM_kurtosis, DM_skewness, class
- 정답: class (1 = 펄서, 0 = 비펄서)

## 절대 규칙
- data/test.csv 는 내가 '최종 판정'이라고 말하기 전까지 절대 읽지 않는다.
- 분할 후에는 data/raw/ 원본을 분석에 쓰지 않는다.
- 전처리는 Pipeline 으로 묶고 기준값은 Train 에서만 구한다.
- random_state=42 로 고정한다.
- 모델 결과는 scoreboard.csv 에 한 줄씩 남긴다.

## 작업 방식
- 코드를 실행하기 전에 무엇을 할지 3줄로 먼저 설명한다.
- 주석과 설명은 한국어로, 고등학생이 이해할 수 있게 쓴다.
- 내가 요청하지 않은 모델, 라이브러리, 파일을 추가하지 않는다.
- 숫자를 보고할 때는 그 숫자를 만든 코드 위치를 함께 알려 준다.
