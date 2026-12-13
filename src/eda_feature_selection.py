import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Windows 한글 폰트 및 마이너스 기호 설정
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

INPUT_PATH = os.path.join("data", "samsung_2024_games.csv")
PROCESSED_PATH = os.path.join("data", "samsung_2024_processed.csv")
FIG_DIR = os.path.join("outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def calculate_vif(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """statsmodels 없이 Scikit-learn으로 VIF(분산팽창요인) 계산"""
    vif_rows = []
    X = df[cols].astype(float).values
    for i, col in enumerate(cols):
        y_col = X[:, i]
        X_others = np.delete(X, i, axis=1)
        reg = LinearRegression().fit(X_others, y_col)
        r2 = reg.score(X_others, y_col)
        vif = float("inf") if r2 >= 0.9999 else round(1.0 / (1.0 - r2), 2)
        vif_rows.append({"Feature": col, "VIF": vif})
    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def plot_corr_heatmap(df: pd.DataFrame, cols: list[str], save_path: str):
    """22개 타격·투구 지표 간 상관관계 히트맵 저장"""
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8, "label": "Pearson 상관계수 (r)"},
        ax=ax,
    )
    ax.set_title(
        "2024 삼성 라이온즈 타격·투구 지표 간 상관관계 히트맵 (22개 지표)",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_selection_diagram(
    raw_games: int,
    valid_games: int,
    leakage_cols: list[str],
    selected_cols: list[str],
    max_vif: float,
    save_path: str,
):
    """피처 선정(Feature Selection) 4단계 아키텍처 다이어그램 저장"""
    fig, ax = plt.subplots(figsize=(11, 8.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.5)
    ax.axis("off")

    ax.text(
        5.0,
        10.1,
        "KBO 경기 승패 예측 피처 선정(Feature Selection) 파이프라인",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#1B263B",
    )

    stages = [
        {
            "y": 8.0,
            "h": 1.45,
            "fc": "#F1F5F9",
            "ec": "#64748B",
            "title_color": "#1E293B",
            "title": f"STEP 1. 원본 박스스코어 수집 및 이진 분류 정제  ({raw_games}경기 → {valid_games}경기)",
            "body": (
                "• 출처: KBO 공식 기록실 API (2024 정규시즌 삼성 라이온즈 전 경기)\n"
                "• 처리: 무승부 2경기 및 메타 컬럼(GAME_ID, DATE, OPPONENT) 제외 → 후보 피처 39개 확보"
            ),
        },
        {
            "y": 5.65,
            "h": 1.55,
            "fc": "#FEF2F2",
            "ec": "#DC2626",
            "title_color": "#991B1B",
            "title": f"STEP 2. 타겟 누수(Data Leakage) 변수 제거  (-{len(leakage_cols)}개 → 33개)",
            "body": (
                f"• 제거 변수: {', '.join(leakage_cols)}\n"
                "• 근거: 득점(R)·타점(RBI)·실점(E_R)·자책(ER)은 승패를 직접 결정짓는 결과 지표이므로 학습에서 차단"
            ),
        },
        {
            "y": 3.25,
            "h": 1.60,
            "fc": "#FFFBEB",
            "ec": "#D97706",
            "title_color": "#92400E",
            "title": "STEP 3. 다중공선성(Multicollinearity) 및 중복 파생 지표 제거  (-22개 → 11개)",
            "body": (
                "• 제거 기준: Pearson |r| ≥ 0.85 및 수식 종속 관계 변수 통합 (OBP·SLG·BA·H·2B·3B → OPS로 집약)\n"
                "• 투구·상대 중복 제거: 이닝·투구수(IP, NP) 및 상대 타격과 중복되는 WHIP 계열 제외"
            ),
        },
        {
            "y": 0.65,
            "h": 1.80,
            "fc": "#EFF6FF",
            "ec": "#074CA1",
            "title_color": "#074CA1",
            "title": f"STEP 4. 최종 핵심 피처 확정  ({len(selected_cols)}개 피처 | 최대 VIF = {max_vif:.2f} < 5.0)",
            "body": (
                "• 경기 환경 (1): IS_HOME (홈/원정 여부)\n"
                "• 자팀 공격·수비 (5): OPS, HR(홈런), BB(4사구), SO(삼진), ERR(실책)\n"
                "• 상대팀 공격·수비 (5): E_OPS, E_HR, E_BB, E_SO, E_ERR"
            ),
        },
    ]

    for idx, st in enumerate(stages):
        box = patches.FancyBboxPatch(
            (0.6, st["y"]),
            8.8,
            st["h"],
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=st["fc"],
            edgecolor=st["ec"],
            linewidth=2.0,
        )
        ax.add_patch(box)

        ax.text(
            0.9,
            st["y"] + st["h"] - 0.32,
            st["title"],
            ha="left",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color=st["title_color"],
        )
        ax.text(
            0.9,
            st["y"] + st["h"] - 0.72,
            st["body"],
            ha="left",
            va="top",
            fontsize=9.8,
            linespacing=1.55,
            color="#334155",
        )

        # 단계 간 화살표 연결
        if idx < len(stages) - 1:
            start_y = st["y"] - 0.14
            end_y = stages[idx + 1]["y"] + stages[idx + 1]["h"] + 0.16
            ax.annotate(
                "",
                xy=(5.0, end_y),
                xytext=(5.0, start_y),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.2, color="#475569"),
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    raw_df = pd.read_csv(INPUT_PATH)
    df = raw_df[raw_df["RESULT"] != -1].copy().reset_index(drop=True)

    print(f"원본 경기 수: {len(raw_df)}경기 → 무승부 제외 후: {len(df)}경기")
    print(f"결측치 총합: {df.isna().sum().sum()}개\n")

    # 1. 히트맵용 22개 지표 (자팀·상대팀 주요 타격·투구 지표 + 승패)
    heatmap_cols = [
        "RESULT", "R", "RBI", "H", "HR", "BB", "SO", "BA", "OBP", "SLG", "OPS",
        "ER", "ERR", "WHIP", "E_R", "E_RBI", "E_H", "E_HR", "E_BB", "E_SO", "E_OPS", "E_WHIP",
    ]
    corr_matrix = df[heatmap_cols].corr()

    # 핵심 고상관 쌍 출력 (포트폴리오 수치 검증용)
    print("=== [1] 주요 고상관 변수 쌍 (|r| >= 0.80) ===")
    high_pairs = []
    for i in range(len(heatmap_cols)):
        for j in range(i + 1, len(heatmap_cols)):
            c1, c2 = heatmap_cols[i], heatmap_cols[j]
            val = corr_matrix.loc[c1, c2]
            if abs(val) >= 0.80:
                high_pairs.append((c1, c2, round(val, 4)))
    for c1, c2, val in sorted(high_pairs, key=lambda x: abs(x[2]), reverse=True):
        print(f"  {c1:>6} <-> {c2:<6} : r = {val:+.4f}")

    # 승패(RESULT)와 상관계수 상위 지표 출력
    print("\n=== [2] 승패(RESULT)와 상관계수 Top 10 (누수 변수 제외 전) ===")
    target_corr = corr_matrix["RESULT"].drop("RESULT").sort_values(key=abs, ascending=False)
    for feat, val in target_corr.head(10).items():
        print(f"  {feat:<6} : r = {val:+.4f}")

    # 히트맵 이미지 저장
    heatmap_path = os.path.join(FIG_DIR, "corr_heatmap.png")
    plot_corr_heatmap(df, heatmap_cols, heatmap_path)
    print(f"\n[저장 완료] 상관관계 히트맵: {heatmap_path}")

    # 2. 타겟 누수 및 다중공선성 제거 → 최종 11개 피처 확정
    leakage_cols = ["R", "RBI", "E_R", "E_RBI", "ER", "E_ER"]
    selected_features = [
        "IS_HOME",
        "OPS", "HR", "BB", "SO", "ERR",
        "E_OPS", "E_HR", "E_BB", "E_SO", "E_ERR",
    ]

    # 최종 피처 VIF 검증
    vif_df = calculate_vif(df, selected_features)
    max_vif = vif_df["VIF"].max()
    print("\n=== [3] 최종 선정 11개 피처 VIF 검증 결과 (기준: < 5.0 양호) ===")
    print(vif_df.to_string(index=False))

    # 피처 선정 다이어그램 저장
    diagram_path = os.path.join(FIG_DIR, "feature_selection.png")
    plot_feature_selection_diagram(
        raw_games=len(raw_df),
        valid_games=len(df),
        leakage_cols=leakage_cols,
        selected_cols=selected_features,
        max_vif=max_vif,
        save_path=diagram_path,
    )
    print(f"\n[저장 완료] 피처 선정 다이어그램: {diagram_path}")

    # 3. 모델링용 전처리 데이터셋 저장
    save_cols = ["GAME_ID", "DATE", "OPPONENT", "RESULT"] + selected_features
    df[save_cols].to_csv(PROCESSED_PATH, index=False, encoding="utf-8-sig")
    print(f"[저장 완료] 모델링용 데이터셋: {PROCESSED_PATH} ({len(df)}행 x {len(save_cols)}열)")


if __name__ == "__main__":
    main()