import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

# Windows 한글 폰트 및 마이너스 기호 설정
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_PATH = os.path.join("data", "samsung_2024_processed.csv")
MODEL_PATH = os.path.join("outputs", "models", "best_model.pkl")
META_PATH = os.path.join("outputs", "models", "model_meta.json")
SIM_FIG_PATH = os.path.join("outputs", "figures", "win_prob_simulation.png")

FEATURE_DESC = {
    "IS_HOME": "홈 경기 여부 (1=홈, 0=원정)",
    "OPS": "자팀 OPS (예: 0.770)",
    "HR": "자팀 홈런 수 (개)",
    "BB": "자팀 4사구 수 (개)",
    "SO": "자팀 삼진 수 (개)",
    "ERR": "자팀 실책 수 (개)",
    "E_OPS": "상대팀 OPS (예: 0.740)",
    "E_HR": "상대팀 홈런 수 (개)",
    "E_BB": "상대팀 4사구 수 (개)",
    "E_SO": "상대팀 삼진 수 (개)",
    "E_ERR": "상대팀 실책 수 (개)",
}


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def predict_matchup(model, features: list[str], stats: dict) -> tuple[float, list[tuple[str, float]]]:
    """가상 경기 스탯을 입력받아 예상 승률(%)과 피처별 로그오즈 기여도 반환"""
    row_df = pd.DataFrame([[stats[f] for f in features]], columns=features)
    win_prob = float(model.predict_proba(row_df)[0, 1]) * 100.0

    # 로지스틱 회귀 표준화 기여도 계산 (z-score * coef)
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    contributions = []
    if hasattr(clf, "coef_"):
        x_scaled = scaler.transform(row_df)[0]
        raw_contribs = x_scaled * clf.coef_[0]
        contributions = sorted(
            zip(features, raw_contribs),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
    return win_prob, contributions


def build_base_stats(meta: dict) -> dict:
    """2024 시즌 평균 스탯 딕셔너리 생성"""
    base = {}
    for feat in meta["features"]:
        mean_val = meta["feature_stats"][feat]["mean"]
        base[feat] = 1.0 if feat == "IS_HOME" else round(mean_val, 3)
    return base


def plot_simulation_dashboard(model, meta: dict, scenarios: list[dict], save_path: str):
    """OPS vs E_OPS 승률 등고선 맵 + What-If 시나리오 비교 차트 저장"""
    df = pd.read_csv(DATA_PATH)
    features = meta["features"]
    base = build_base_stats(meta)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # [좌측] OPS vs E_OPS 승률 등고선 (나머지 지표는 시즌 평균 고정)
    ax1 = axes[0]
    ops_grid = np.linspace(0.35, 1.25, 80)
    e_ops_grid = np.linspace(0.35, 1.25, 80)
    XX, YY = np.meshgrid(ops_grid, e_ops_grid)

    grid_rows = []
    for o, eo in zip(XX.ravel(), YY.ravel()):
        r = base.copy()
        r["OPS"] = o
        r["E_OPS"] = eo
        grid_rows.append([r[f] for f in features])
    grid_df = pd.DataFrame(grid_rows, columns=features)
    ZZ = (model.predict_proba(grid_df)[:, 1] * 100.0).reshape(XX.shape)

    contourf = ax1.contourf(XX, YY, ZZ, levels=np.linspace(0, 100, 21), cmap="RdBu", alpha=0.78)
    boundary = ax1.contour(XX, YY, ZZ, levels=[50.0], colors=["#0F172A"], linewidths=2.2, linestyles="--")
    ax1.clabel(boundary, fmt="승률 50%%", fontsize=9.5, inline=True)

    wins = df[df["RESULT"] == 1]
    losses = df[df["RESULT"] == 0]
    ax1.scatter(wins["OPS"], wins["E_OPS"], c="#074CA1", edgecolors="white", s=45, linewidth=0.7, label="실제 승리 (78경기)")
    ax1.scatter(losses["OPS"], losses["E_OPS"], c="#DC2626", edgecolors="white", s=45, marker="X", linewidth=0.6, label="실제 패배 (64경기)")

    cbar = fig.colorbar(contourf, ax=ax1, shrink=0.92)
    cbar.set_label("예상 승률 (%)", fontsize=10)
    ax1.set_xlabel("삼성 라이온즈 OPS (OPS)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("상대팀 OPS (E_OPS)", fontsize=11, fontweight="bold")
    ax1.set_title("OPS vs 상대 OPS 승률 예측 시뮬레이션 맵", fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    ax1.set_xlim(0.35, 1.25)
    ax1.set_ylim(0.35, 1.25)

    # [우측] What-If 시나리오별 예상 승률 비교
    ax2 = axes[1]
    names = [s["name"] for s in scenarios]
    probs = [s["win_prob"] for s in scenarios]
    colors = ["#074CA1" if p >= 50 else "#DC2626" for p in probs]

    bars = ax2.barh(names[::-1], probs[::-1], color=colors[::-1], height=0.55)
    ax2.axvline(50.0, color="#475569", linestyle="--", linewidth=1.3, label="승패 분기점 (50%)")
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("예상 승률 (%)", fontsize=11, fontweight="bold")
    ax2.set_title("What-If 가상 경기 시나리오별 예상 승률", fontsize=12.5, fontweight="bold", pad=12)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", frameon=True, fontsize=9)

    for bar, p in zip(bars, probs[::-1]):
        ax2.text(p + 1.8, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", ha="left", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_interactive_cli(model, meta: dict):
    """사용자 직접 입력 기반 대화형 승률 시뮬레이터"""
    features = meta["features"]
    base = build_base_stats(meta)

    print("\n=== [대화형 승률 시뮬레이터] ===")
    print("각 항목에 원하는 숫자를 입력하세요. (Enter만 누르면 2024 시즌 평균값 자동 적용 / 'q' 입력 시 종료)")

    while True:
        cmd = input("\n시뮬레이션을 실행하시겠습니까? (Enter: 시작 / q: 종료): ").strip().lower()
        if cmd == "q":
            print("시뮬레이터를 종료합니다.")
            break

        user_stats = {}
        aborted = False
        for feat in features:
            default_val = base[feat]
            raw = input(f"  - {FEATURE_DESC[feat]} [기본값 {default_val}]: ").strip()
            if raw.lower() == "q":
                aborted = True
                break
            if raw == "":
                user_stats[feat] = default_val
            else:
                try:
                    user_stats[feat] = float(raw)
                except ValueError:
                    print(f"    잘못된 입력으로 기본값({default_val})을 적용합니다.")
                    user_stats[feat] = default_val

        if aborted:
            print("시뮬레이터를 종료합니다.")
            break

        prob, contribs = predict_matchup(model, features, user_stats)
        verdict = "승리 우세" if prob >= 50.0 else "패배 우세"
        top3 = ", ".join([f"{k}({v:+.2f})" for k, v in contribs[:3]])

        print("\n--------------------------------------------------")
        print(f"  삼성 라이온즈 예상 승률 : {prob:.1f}% ({verdict})")
        print(f"  핵심 승패 기여 요인 Top3 : {top3}")
        print("--------------------------------------------------")


def main():
    model, meta = load_artifacts()
    features = meta["features"]
    base = build_base_stats(meta)

    # 1. 대표 What-If 시나리오 4종 정의
    scenario_specs = [
        ("시나리오 1\n시즌 평균 경기력", {}),
        ("시나리오 2\n장타·타선 폭발", {"OPS": 0.920, "HR": 2.0, "BB": 5.0}),
        ("시나리오 3\n마운드 호투 (투수전)", {"OPS": 0.650, "HR": 0.0, "E_OPS": 0.540, "E_HR": 0.0, "E_BB": 2.0}),
        ("시나리오 4\n실책·볼넷 난조", {"ERR": 2.0, "E_OPS": 0.860, "E_BB": 6.0, "E_HR": 2.0}),
    ]

    print(f"=== 2024 삼성 라이온즈 승률 예측 시뮬레이터 (엔진: {meta['best_model_name']}) ===\n")
    print("[What-If 시나리오 시뮬레이션 결과]")

    scenarios = []
    for name, overrides in scenario_specs:
        st = base.copy()
        st.update(overrides)
        prob, contribs = predict_matchup(model, features, st)
        top3 = ", ".join([f"{k}({v:+.2f})" for k, v in contribs[:3]])
        clean_name = name.replace("\n", " - ")
        print(f"  • {clean_name:<26} → 예상 승률: {prob:5.1f}% | 주요 요인: {top3}")
        scenarios.append({"name": name, "win_prob": prob, "stats": st})

    # 2. 시뮬레이션 대시보드 이미지 저장
    plot_simulation_dashboard(model, meta, scenarios, SIM_FIG_PATH)
    print(f"\n[저장 완료] 시뮬레이션 대시보드 차트: {SIM_FIG_PATH}")

    # 3. 대화형 시뮬레이터 실행
    run_interactive_cli(model, meta)


if __name__ == "__main__":
    main()