# ⚾ 2024 삼성 라이온즈 KBO 경기 승패 예측 및 승률 시뮬레이터

2024 KBO 정규시즌 삼성 라이온즈 전 경기(144경기) 박스스코어 데이터를 수집하고, 다중공선성 제거 및 통계적 피처 엔지니어링을 거쳐 경기당 승리 확률을 예측하는 머신러닝 시뮬레이션 프로젝트입니다.

---

## 1. 프로젝트 파이프라인 및 주요 성과

1. **데이터 수집 및 정형화 (`src/collect_data.py`)**
   - 2024 정규시즌 삼성 라이온즈 144경기(78승 64패 2무)의 팀 타격·투수·수비 기록과 동일 경기 상대 팀(`E_`) 지표(총 43개 변수)를 수집하여 `data/samsung_2024_games.csv` 구축
2. **EDA 및 다중공선성 기반 피처 선정 (`src/eda_feature_selection.py`)**
   - 무승부 제외 142경기를 대상으로 상관계수 히트맵 분석 및 **VIF(분산팽창계수) < 5** 검증 수행
   - 중복·파생 변수를 제거하고 승패 설명력이 높은 **핵심 11개 피처** 선별 (`data/samsung_2024_processed.csv`)
3. **모델 학습 및 교차검증 비교 (`src/train_evaluate.py`)**
   - `Logistic Regression`, `Random Forest`, `Gradient Boosting` 3종 비교 평가
   - **최종 모델 선정 (Logistic Regression):** 5-Fold 교차검증 기준 **Accuracy 87.51% / F1-score 0.8867 / ROC-AUC 0.9478**로 전 지표 1위 기록 (테스트셋 기준 **Accuracy 86.21% / F1 0.8571 / ROC-AUC 0.9519**)
4. **경기 시나리오 승률 시뮬레이터 (`src/simulator.py`)**
   - OPS, 출루율, 피안타, 볼넷, 실책 등 주요 경기 지표 변화에 따른 삼성 라이온즈의 기대 승률(11.3% ~ 87.8%) 민감도 분석 및 대화형 예측 지원

---

## 2. 주요 분석 시각화 결과

### ① 상관관계 분석 및 핵심 피처 선정 (VIF < 5)
| 상관계수 히트맵 | 최종 선정 11개 피처 중요도 |
| :---: | :---: |
| ![Correlation Heatmap](outputs/figures/corr_heatmap.png) | ![Feature Selection](outputs/figures/feature_selection.png) |

### ② 모델 성능 비교 및 혼동 행렬
| 3개 모델 교차검증·테스트 성능 비교 | 최종 모델(Logistic Regression) 혼동 행렬 |
| :---: | :---: |
| ![Model Comparison](outputs/figures/model_comparison.png) | ![Confusion Matrix](outputs/figures/confusion_matrix.png) |

### ③ 회귀 계수 기여도 및 시나리오별 승률 시뮬레이션
| 로지스틱 회귀 피처 가중치 | 시나리오별 기대 승률 변화 |
| :---: | :---: |
| ![Feature Importance](outputs/figures/feature_importance.png) | ![Win Probability Simulation](outputs/figures/win_prob_simulation.png) |

---

## 3. 프로젝트 구조 및 실행 방법

```text
KBO_Project/
├── data/
│   ├── samsung_2024_games.csv        # 2024 시즌 원본 수집 데이터 (144경기 × 43열)
│   └── samsung_2024_processed.csv    # 전처리 및 VIF 검증 완료 데이터 (142경기 × 15열)
├── src/
│   ├── collect_data.py               # 2024 시즌 경기 기록 수집 스크립트
│   ├── eda_feature_selection.py      # EDA, 상관관계 및 VIF 피처 선정
│   ├── train_evaluate.py             # 모델 3종 학습·교차검증·평가 및 저장
│   └── simulator.py                  # 시나리오별 승률 예측 시뮬레이터
├── outputs/
│   ├── figures/                      # 분석 및 모델 평가 시각화 PNG (6종)
│   └── models/                       # 최종 학습 모델(best_model.pkl) 및 메타데이터
└── requirements.txt
```

```bash
# 1. 패키지 설치
pip install -r requirements.txt

# 2. 데이터 전처리 → 모델 학습 → 승률 시뮬레이터 순차 실행
python src/eda_feature_selection.py
python src/train_evaluate.py
python src/simulator.py
```
