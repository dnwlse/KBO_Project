import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# Windows 한글 폰트 및 마이너스 기호 설정
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

INPUT_PATH = os.path.join("data", "samsung_2024_processed.csv")
FIG_DIR = os.path.join("outputs", "figures")
MODEL_DIR = os.path.join("outputs", "models")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "IS_HOME",
    "OPS", "HR", "BB", "SO", "ERR",
    "E_OPS", "E_HR", "E_BB", "E_SO", "E_ERR",
]

FEATURE_LABELS = {
    "IS_HOME": "홈 경기 여부 (IS_HOME)",
    "OPS": "자팀 OPS (OPS)",
    "HR": "자팀 홈런 (HR)",
    "BB": "자팀 4사구 (BB)",
    "SO": "자팀 삼진 (SO)",
    "ERR": "자팀 실책 (ERR)",
    "E_OPS": "상대팀 OPS (E_OPS)",
    "E_HR": "상대팀 홈런 (E_HR)",
    "E_BB": "상대팀 4사구 (E_BB)",
    "E_SO": "상대팀 삼진 (E_SO)",
    "E_ERR": "상대팀 실책 (E_ERR)",
}


def plot_model_comparison(results_df: pd.DataFrame, save_path: str):
    """3개 모델의 Test Accuracy, F1-score, ROC-AUC 비교 막대그래프"""
    plot_df = results_df.melt(
        id_vars="Model",
        value_vars=["Test_Accuracy", "Test_F1", "Test_ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    metric_map = {
        "Test_Accuracy": "Accuracy",
        "Test_F1": "F1-score",
        "Test_ROC_AUC": "ROC-AUC",
    }
    plot_df["Metric"] = plot_df["Metric"].map(metric_map)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    palette = ["#074CA1", "#2B7DE9", "#64B5F6"]
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette=palette, ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9.5, fontweight="bold")

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("점수 (Score)", fontsize=11)
    ax.set_xlabel("")
    ax.set_title("분류 모델별 테스트셋 정량 성능 비교", fontsize=14, fontweight="bold", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="평가 지표", loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, model_name: str, acc: float, f1: float, save_path: str):
    """최종 모델 혼동 행렬 시각화 (건수 + 행 기준 비율 표기)"""
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}건\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 13, "fontweight": "bold"},
        xticklabels=["패배 예측 (0)", "승리 예측 (1)"],
        yticklabels=["실제 패배 (0)", "실제 승리 (1)"],
        ax=ax,
    )
    ax.set_xlabel("예측값 (Predicted)", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("실제값 (Actual)", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_title(
        f"최종 모델 혼동 행렬 ({model_name})\nTest Accuracy: {acc * 100:.1f}% | F1-score: {f1:.3f}",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_impact(best_pipeline: Pipeline, model_name: str, save_path: str):
    """최종 모델의 피처 영향력(표준화 회귀계수 또는 Feature Importance) 시각화"""
    clf = best_pipeline.named_steps["clf"]
    labels = [FEATURE_LABELS[f] for f in FEATURES]

    fig, ax = plt.subplots(figsize=(9.5, 6.0))

    if hasattr(clf, "coef_"):
        values = clf.coef_[0]
        imp_df = pd.DataFrame({"Feature": labels, "Value": values})
        imp_df = imp_df.reindex(imp_df["Value"].abs().sort_values(ascending=True).index)
        colors = ["#074CA1" if v > 0 else "#DC2626" for v in imp_df["Value"]]

        bars = ax.barh(imp_df["Feature"], imp_df["Value"], color=colors, edgecolor="none", height=0.65)
        ax.axvline(0, color="#334155", linewidth=1.1)

        max_abs = max(abs(imp_df["Value"].min()), abs(imp_df["Value"].max()))
        ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)

        for bar, val in zip(bars, imp_df["Value"]):
            offset = max_abs * 0.03 if val >= 0 else -max_abs * 0.03
            ha = "left" if val >= 0 else "right"
            ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=9.5, fontweight="bold")

        ax.set_xlabel("표준화 회귀 계수 (양수: 승리 기여 / 음수: 패배 기여)", fontsize=10.5)
        ax.set_title(f"승패 예측 핵심 영향 요인 — {model_name} 표준화 계수", fontsize=13.5, fontweight="bold", pad=14)
    else:
        values = clf.feature_importances_
        imp_df = pd.DataFrame({"Feature": labels, "Value": values}).sort_values("Value", ascending=True)
        bars = ax.barh(imp_df["Feature"], imp_df["Value"], color="#074CA1", height=0.65)

        max_val = imp_df["Value"].max()
        ax.set_xlim(0, max_val * 1.2)
        for bar, val in zip(bars, imp_df["Value"]):
            ax.text(val + max_val * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=9.5, fontweight="bold")

        ax.set_xlabel("변수 중요도 (Feature Importance)", fontsize=10.5)
        ax.set_title(f"승패 예측 핵심 영향 요인 — {model_name} 변수 중요도", fontsize=13.5, fontweight="bold", pad=14)

    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(INPUT_PATH)
    X = df[FEATURES]
    y = df["RESULT"]

    # 계층적 분할 (Train 80% / Test 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"데이터 분할: Train {len(X_train)}경기 (승 {y_train.sum()} / 패 {(y_train == 0).sum()}) | "
          f"Test {len(X_test)}경기 (승 {y_test.sum()} / 패 {(y_test == 0).sum()})\n")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=2, random_state=42)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    summary_rows = []
    fitted_models = {}

    for name, pipe in models.items():
        # 1) 학습셋 5-Fold 교차검증
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
        )

        # 2) 전체 학습셋 재학습 후 테스트셋 평가
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        summary_rows.append({
            "Model": name,
            "CV_Accuracy": round(cv_res["test_accuracy"].mean(), 4),
            "CV_F1": round(cv_res["test_f1"].mean(), 4),
            "CV_ROC_AUC": round(cv_res["test_roc_auc"].mean(), 4),
            "Test_Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Test_Precision": round(precision_score(y_test, y_pred), 4),
            "Test_Recall": round(recall_score(y_test, y_pred), 4),
            "Test_F1": round(f1_score(y_test, y_pred), 4),
            "Test_ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        })

    results_df = pd.DataFrame(summary_rows).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
    print("=== [1] 모델별 교차검증(5-Fold CV) 및 테스트셋 정량 평가 ===")
    print(results_df.to_string(index=False))

    # 최적 모델 선정 (학습셋 5-Fold CV ROC-AUC 기준 → 테스트셋 편향 차단)
    best_row = results_df.iloc[0]
    best_name = best_row["Model"]
    best_pipe = fitted_models[best_name]
    y_pred_best = best_pipe.predict(X_test)

    print(f"\n=== [2] 최종 선정 모델: {best_name} (5-Fold CV ROC-AUC 기준 1위) ===")
    print(f"  - Test Accuracy : {best_row['Test_Accuracy'] * 100:.2f}%")
    print(f"  - Test F1-score : {best_row['Test_F1']:.4f}")
    print(f"  - Test ROC-AUC  : {best_row['Test_ROC_AUC']:.4f}")
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred_best, target_names=["패배(0)", "승리(1)"]))

    # 시각화 3종 저장
    comp_path = os.path.join(FIG_DIR, "model_comparison.png")
    cm_path = os.path.join(FIG_DIR, "confusion_matrix.png")
    imp_path = os.path.join(FIG_DIR, "feature_importance.png")

    plot_model_comparison(results_df, comp_path)
    plot_confusion_matrix(
        y_test, y_pred_best, best_name,
        best_row["Test_Accuracy"], best_row["Test_F1"], cm_path,
    )
    plot_feature_impact(best_pipe, best_name, imp_path)

    print(f"[저장 완료] 모델 비교 차트: {comp_path}")
    print(f"[저장 완료] 혼동 행렬: {cm_path}")
    print(f"[저장 완료] 영향 요인 그래프: {imp_path}")

    # 최적 모델 및 시뮬레이터용 통계 메타데이터 저장
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    meta_path = os.path.join(MODEL_DIR, "model_meta.json")
    joblib.dump(best_pipe, model_path)

    feature_stats = {
        col: {
            "mean": round(float(df[col].mean()), 4),
            "win_mean": round(float(df[df["RESULT"] == 1][col].mean()), 4),
            "loss_mean": round(float(df[df["RESULT"] == 0][col].mean()), 4),
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4),
        }
        for col in FEATURES
    }

    meta = {
        "best_model_name": best_name,
        "features": FEATURES,
        "metrics": best_row.to_dict(),
        "feature_stats": feature_stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[저장 완료] 최적 모델 파일: {model_path}")
    print(f"[저장 완료] 시뮬레이터 메타데이터: {meta_path}")


if __name__ == "__main__":
    main()