# 03_eda.py
# 목적: Train 만 보고 탐색 그래프 2개를 그린다. (Valid·Test 는 보지 않는다)
#   그래프 1: 열마다 펄서/비펄서 분포 비교 (상자 그림)
#   그래프 2: 열끼리, 그리고 정답(class)과의 상관계수 표
# 추가로 이상치 개수(IQR 기준)를 세어 '지울지 말지' 판단 근거로 출력한다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, FIG_DIR, TARGET, load_split  # noqa: E402

X, y = load_split("train")
df = X.assign(**{TARGET: y})
FIG_DIR.mkdir(exist_ok=True)

# ---- 그래프 1: 열별 상자 그림 (펄서 vs 비펄서) ----
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), FEATURES):
    data = [df.loc[df[TARGET] == 0, col], df.loc[df[TARGET] == 1, col]]
    ax.boxplot(data, tick_labels=["Non-pulsar (0)", "Pulsar (1)"], showfliers=False)
    ax.set_title(col)
fig.suptitle("Train: feature distribution by class (outlier dots hidden)")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda1_boxplot_by_class.png", dpi=120)
plt.close(fig)

# ---- 그래프 2: 상관계수 히트맵 ----
corr = df.corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax)
ax.set_title("Train: correlation matrix")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda2_correlation.png", dpi=120)
plt.close(fig)

# ---- 숫자 출력 ----
print("=== 정답(class)과의 상관계수 (Train) ===")
print(corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False).round(3).to_string())

print("\n=== IQR 기준 이상치 개수와 그중 펄서 비율 (Train) ===")
# IQR 이상치: Q1 - 1.5*IQR 보다 작거나 Q3 + 1.5*IQR 보다 큰 값
for col in FEATURES:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
    print(f"{col:<18} 이상치 {mask.sum():>5}개, 그중 펄서 {df.loc[mask, TARGET].mean()*100:5.1f}%")
print(f"\n(참고: Train 전체 펄서 비율 {df[TARGET].mean()*100:.1f}%)")
print(f"그래프 저장: {FIG_DIR}")
