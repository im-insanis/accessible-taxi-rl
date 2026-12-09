# 실제 장애인콜택시 이용 데이터를 활용한 형평성 중심 강화학습 배차 최적화
**Fairness-Aware Reinforcement Learning for Accessible Taxi Dispatch Using Real-World Trip Data**

서강대학교 강화학습 프로젝트 · 120260276 이지은 (1인 팀)

서울시설공단 장애인콜택시 2025년 탑승내역 **1,729,476건**을 사용했습니다. 그중 특장차 완료 운행 1,167,494건으로 하루 단위 배차 시뮬레이터를 만들고 실제 대기시간과 맞춰 보정·검증했습니다. 그 위에서 DQN 계열 에이전트를 학습시켜 **평균 대기시간(효율)과 장시간 대기(형평)를 함께** 평가합니다.

- 보고서(PPT): [`report/report.pptx`](report/report.pptx)
- 학습된 모델: [`models/`](models/) (각 `.pt` 파일을 바로 내려받을 수 있음, [모델 목록](#학습된-모델-다운로드))
- 결과 요약: [`results/summary.md`](results/summary.md)

## 핵심 결과 (시뮬레이션, 테스트 2025-11~12월 61일 × 5 seeds, 평균 ± 95% CI)

| 정책 | 평균 대기(분) | P95(분) | 최대(분) | 60분 초과분 평균(분) | 최악 자치구 평균(분) |
|---|---|---|---|---|---|
| FCFS (= Longest Waiting) | 1,614 | 7,409 | 8,316 | 1,556 | 2,499 |
| Threshold60 | 695 | 3,728 | 4,646 | 647 | 1,145 |
| Nearest | 39.5 ± 0.2 | 116.4 ± 0.7 | 305 ± 4 | 7.8 ± 0.1 | 64.0 ± 1.2 |
| 고정 β=0.1 (λ=0 기준 검증 튜닝) | 39.2 ± 0.1 | 100.1 ± 0.8 | 217 ± 4 | 5.6 ± 0.1 | 55.4 ± 0.6 |
| 고정 β=0.2 (λ=2 기준 검증 튜닝) | 39.9 ± 0.2 | 94.8 ± 0.7 | 195 ± 4 | 4.9 ± 0.1 | 52.4 ± 0.7 |
| DQN (λ=0) | 39.7 ± 0.3 | 104.5 ± 3.0 | 242 ± 12 | 6.3 ± 0.4 | 57.5 ± 1.5 |
| Double DQN (λ=0) | 39.6 ± 0.2 | 106.3 ± 3.1 | 239 ± 13 | 6.5 ± 0.4 | 57.1 ± 1.9 |
| **형평성 DDQN (λ=2, τ=60)** | 40.2 ± 0.2 | **96.1 ± 2.2** | 202 ± 9 | 5.1 ± 0.3 | 52.7 ± 1.4 |
| 정식화 A: Direct DDQN | 60.2 ± 20.0 | 195.6 ± 80.3 | 635 ± 125 | 23.7 ± 15.9 | 102.0 ± 42.8 |

전체 표와 쌍대 비교는 [`results/summary.md`](results/summary.md), 하이퍼파라미터 결과는 [`results/hparam.md`](results/hparam.md)에 있습니다.

![trade-off](figures/tradeoff.png)

| 질문 | 답 | 근거 (쌍대 차이 95% CI) |
|---|---|---|
| RQ1 | **아니오** | Double DQN − Nearest 평균 대기 +0.04 ± 0.13분(유의하지 않음). 튜닝된 고정 β=0.1 대비 +0.41 ± 0.14분. 후보를 직접 고르는 정식화 A는 +20.6분 |
| RQ2 | **예** | Nearest는 붕괴하지 않는 규칙 중 P95가 가장 길다. β=0.1은 평균(−0.37 ± 0.08)과 P95(−16.3 ± 0.4)를 **동시에** 개선 → 효율만 좇는 정책은 장시간 대기를 불필요하게 늘린다. 반대로 순수 공정 규칙(FCFS)은 대기열 폭주로 모두를 악화시킨다 |
| RQ3 | **부분적으로 예** | 형평성 DDQN − Nearest: P95 −20.2 ± 2.4분, 목적함수 −4.72 ± 0.61. λ = 0→0.5→1→2→5에 따라 P95 106→102→101→96→94분. 다만 튜닝된 고정 β=0.2 대비 목적함수는 +0.85 ± 0.33으로 넘지 못함 |

**학습된 정책의 해석**: λ=0으로 학습한 DQN도 수요 피크(8~16시)에는 β≈0.07~0.1로 효율을, 한산한 밤·저녁에는 β≈0.2~0.3으로 오래 기다린 사람을 우선했습니다. 여유가 있을 때 형평성에 투자하는 전략을 보상만으로 학습한 것입니다(`figures/policy_beta_by_hour.png`).

**β 제어로 얻을 수 있는 이득의 상한** (`scripts/oracle_bound.py`, [`results/oracle_bound.md`](results/oracle_bound.md)): 그날 결과를 미리 알고 β를 고르는 사후 오라클과 비교했습니다. 정식화 B에서는 어떤 RL 기법도 이 오라클을 넘을 수 없습니다.

| 정책 | 평균 대기 (고정 β=0.1 대비) | λ=2 목적함수 (고정 β=0.2 대비) |
|---|---|---|
| 하루 오라클 (날짜별 최적 β) | −0.53 ± 0.06분 | −0.96 ± 0.23 |
| 시간대 오라클 (00–07/07–12/12–18/18–24시별 최적 β, 탐욕적 탐색) | −0.90 ± 0.07분 | −1.69 ± 0.29 |
| 학습된 RL (Double DQN / Fair DDQN) | +0.41 ± 0.14분 | +0.85 ± 0.33 |

답을 미리 알아도 개선 폭은 약 2~3%입니다. 오라클은 우연히 좋았던 결과까지 고르므로 이 상한은 낙관적입니다. 따라서 PPO 같은 다른 RL 기법으로 바꿔도 이 구조에서는 이득이 작습니다. 의미 있는 개선을 하려면 빈 차 재배치처럼 행동 공간을 넓혀야 합니다.

**정직한 요약**: RL은 Nearest보다 꼬리를 줄였지만, 평균 효율과 형평성 목적 모두에서 **검증기간에 튜닝한 단순 고정 규칙을 넘지 못했습니다.** 이 프로젝트의 가장 실용적인 발견은 "대기시간에 작은 가중치(β≈0.1~0.2)를 더하는 것만으로 평균 손실 없이 장시간 대기를 크게 줄일 수 있다"는 점입니다. 이 결과는 시뮬레이션 결과이며, 실제 운영 효과와 구분해야 합니다.

### 학습된 모델 다운로드
아래 링크를 누르면 체크포인트 파일(.pt, 각 25~83KB)이 바로 다운로드됩니다. 전체 목록은 [`models/`](https://github.com/im-insanis/accessible-taxi-rl/tree/main/models) 폴더에 있습니다.

| 모델 | 다운로드 (학습 seed별) |
|---|---|
| DQN (λ=0) | [s0](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_dqn_s0.pt) · [s1](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_dqn_s1.pt) · [s2](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_dqn_s2.pt) · [s3](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_dqn_s3.pt) · [s4](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_dqn_s4.pt) |
| Double DQN (λ=0) | [s0](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_ddqn_s0.pt) · [s1](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_ddqn_s1.pt) · [s2](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_ddqn_s2.pt) · [s3](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_ddqn_s3.pt) · [s4](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_ddqn_s4.pt) |
| 형평성 DDQN (λ=2, τ=60) | [s0](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_fair_s0.pt) · [s1](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_fair_s1.pt) · [s2](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_fair_s2.pt) · [s3](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_fair_s3.pt) · [s4](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/B_main_fair_s4.pt) |
| 정식화 A Direct DDQN | [s0](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/A_direct_s0.pt) · [s1](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/A_direct_s1.pt) · [s2](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/A_direct_s2.pt) · [s3](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/A_direct_s3.pt) · [s4](https://github.com/im-insanis/accessible-taxi-rl/raw/main/models/A_direct_s4.pt) |
| 하이퍼파라미터 변형 (λ, τ, lr, window, n-step, Dueling; 3 seeds) | [`models/`](https://github.com/im-insanis/accessible-taxi-rl/tree/main/models) 폴더의 `B_hp_*_s{0..2}.pt` |

불러오는 방법은 [7. 실행 방법](#7-실행-방법)에 있습니다.

---

## 1. 연구 질문

| | 질문 |
|---|---|
| **RQ1** | 강화학습 배차 정책이 기존 휴리스틱보다 평균 대기시간을 줄일 수 있는가? |
| **RQ2** | 평균 대기시간을 최소화하는 정책이 일부 이용자의 장시간 대기를 악화시키는가? |
| **RQ3** | 형평성을 고려한 보상함수가 효율성과 형평성의 균형을 개선하는가? |

## 2. 데이터

| 데이터 | 출처 | 용도 |
|---|---|---|
| 서울시설공단_장애인콜택시 탑승내역 (2025) | [data.go.kr 15115859](https://www.data.go.kr/data/15115859/fileData.do) | 시뮬레이션 수요(재생), 운행시간, 이동시간 모형, 차량 규모 추정 |
| 서울시설공단_장애인콜택시 시간대별 대기시간 (2025) | [data.go.kr 15147613](https://www.data.go.kr/data/15147613/fileData.do) | 대기시간 정의 검증 |
| 서울시설공단_장애인콜택시 시간대별 탑승건수 (2025) | [data.go.kr 15147614](https://www.data.go.kr/data/15147614/fileData.do) | 수요 집계 검증 |
| 행정동 경계 (2025-07-01) | [vuski/admdongkor](https://github.com/vuski/admdongkor) | 출발·도착 행정동 중심 좌표 |

서울 열린데이터광장의 "장애인콜택시 일별 이용 현황"(OA-13550)은 2026-12 확인 당시 "파일이 없습니다 / 서비스 종료" 상태라 사용하지 못했습니다. 운행 차량 수는 탑승내역에서 직접 추정했습니다(아래 가정 A2).

**원본 이용 기록은 저장소에 올리지 않습니다.** `scripts/download_data.py`가 포털의 다운로드 절차를 그대로 재현해 `data/raw/`에 내려받습니다.

### 전처리 요약 (`scripts/preprocess.py`)
1. 특장차(휠체어 리프트 차량, 전체의 81%, 24시간 운영) 중 승차·하차가 기록된 **완료 운행 1,167,494건**을 사용합니다. 임차택시는 이용 자격과 운영시간(평일 주간)이 다른 별도 차량군이라 제외했습니다.
2. 탑승 가능 시각 = `max(접수일시, 예정일시)` (예약 호출은 예정 시각 전에 배차할 수 없음)
3. 대기시간 = `승차일시 − 탑승 가능 시각`. 공식 시간대별 대기시간평균을 가장 잘 재현한 정의입니다(상관 0.98, 평균 절대오차 2.3분, [`results/eda_definitions.md`](results/eda_definitions.md)).
4. 출발·도착 행정동 → 행정동 경계 중심점(km 좌표). 동 단위 매칭은 출발 99.4%, 도착 98.6%이며, 개편 전 동 이름은 같은 이름 줄기의 동들로 보정했습니다.
5. 날짜 분할: **학습 1~8월(243일) / 검증 9~10월(61일) / 테스트 11~12월(61일)**
6. **장애유형은 사용하지 않습니다.** 차량 종류와 거의 무관했고(유형별 임차택시 비중 19~36%), 배차 근거로 쓰면 차별이 될 수 있기 때문입니다.

## 3. 시뮬레이션 환경 (`src/atrl/sim.py`)

하루를 재생하는 이산사건 시뮬레이터입니다. **실제 데이터와 가정을 구분해** 표로 정리했습니다.

| 구성 | 실제 데이터 | 가정·추정 (근거) |
|---|---|---|
| 호출 시각·출발지·목적지 | ✔ 탑승내역 그대로 재생 | 위치는 행정동 중심점으로 근사 |
| 운행시간 (승차→하차) | ✔ 관측값 그대로 사용 | — |
| 빈차 이동시간 | — | **A1** 시간대별 선형식 `a_h + b_h × 직선거리`를 학습기간 운행으로 적합(중앙 절대오차 약 4분). 시뮬레이션 접근시간 중앙값 14.7분, 실제 배차→승차 18.1분 |
| 근무 차량 수 | — | **A2** 30분 구간별 실제 최대 동시운행 수(차량 수의 하한) × α. α=0.85는 학습기간에서 보정 |
| 차량 투입 위치 | — | **A3** 차고지 정보가 없어 해당 시각 전후 1시간 호출 출발지에서 무작위로 선택 |
| 취소 | — | **A4** 완료 운행만 사용(취소 호출은 운행시간 정보가 없음) |

**검증** (검증기간 9~10월, Nearest 정책, α=0.85): 평균 대기 시뮬레이션 39.9분 vs 실제 41.5분, P90 81.8 vs 80.6분, 60분 초과 비율 16.4% vs 19.4%. 다만 일별 상관(0.28)과 시간대별 상관(0.60)은 낮습니다. 특히 **저녁(18~23시) 실제 대기가 시뮬레이션보다 15~25분 깁니다.** 연간 평균 수준은 맞지만 하루 안의 변동은 덜 정확하다는 한계가 있습니다([`results/sim_validation.md`](results/sim_validation.md)).

## 4. MDP 설계

### 공통 비용(보상)
아직 태우지 못한 모든 호출이 대기하는 동안 비용이 계속 쌓입니다.

```
d(cost)/dt = Σ_{미탑승 i} [ 1 + λ · 1(대기_i > τ) ]   ⇒   하루 총비용 = Σ_i [ w_i + λ · max(0, w_i − τ) ]
reward = −(다음 결정까지 쌓인 비용) / scale
```
λ=0이면 평균 대기 최소화, λ>0이면 τ분(기본 60분)을 넘긴 대기에 추가 페널티를 줍니다. 배차 순간에 비용을 매기면 오래 기다린 사람을 뒤로 미룰수록 이득이 되는 편향이 생기므로, 시간에 따라 쌓이는 방식을 택했습니다. "보상 합계 = 목적함수"는 `scripts/test_sim.py`에서 수치로 검증합니다.

### 정식화 A: 후보 직접 선택 (`scripts/train.py`)
- **결정 시점**: 차량이 비었고 대기 호출이 있을 때(하루 약 3천 회)
- **행동**: 후보 8건(가장 가까운 4건 + 가장 오래 기다린 4건) 중 하나
- **상태**: 전역 8차원(시각, 대기열 길이, 평균·최대 대기, τ 초과 비율, 근무 차량 수 등) + 후보별 8차원(접근시간, 현재 대기, 예상 탑승 시점 대기, 예상 운행시간, 주변 대기 밀도, 순위)
- 결과: 학습이 불안정하고 Nearest보다 나빴습니다(§6).

### 정식화 B: 우선순위 제어 (`src/atrl/control.py`, **주 실험**)
- **결정 시점**: 15분마다(하루 약 96회)
- **행동**: 도시 전체 우선순위 가중치 β ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}. 빈 차량은 `argmin_j(접근시간_j − β·대기_j)`로 호출을 고릅니다. β=0은 Nearest와 같습니다.
- **상태** 12차원: 시각(sin, cos), 주말 여부, 대기열 길이, 평균·최대 대기, τ 초과 비율, 근무 차량 수, 30분 뒤 근무 차량 변화, 최근 30분 호출 수, 빈 차량 수, 직전 β
- **할인**: 반-마르코프(SMDP) `γ^(경과 분)`, γ=0.993/분(15분당 0.90)

## 5. 알고리즘 (`src/atrl/dqn.py`, 직접 구현)

| 항목 | 정식화 A | 정식화 B |
|---|---|---|
| Q-네트워크 | 후보 공유 MLP `f([전역, 후보])` 128-128 (Dueling) | `f([상태, onehot(행동)])` 64-64 |
| 알고리즘 | Double DQN + Dueling | DQN / Double DQN / 형평성 DDQN(λ=2) |
| 학습률 · 배치 · 버퍼 | 1e-4 · 256 · 300k | 3e-4 · 64 · 100k |
| 타깃 네트워크 갱신 | 2,000 업데이트마다 | 500 업데이트마다 |
| 탐색 ε | 0.05→0.01, Nearest 시연 10일로 버퍼 예열 | 1.0→0.05 (전체의 50% 구간에서 선형 감소) |
| 학습량 | 60일(약 18만 결정) | 1,000일(약 9.6만 결정) |
| 손실 · 클리핑 | Huber · 기울기 노름 10 | Huber · 기울기 노름 10 |
| 모델 선택 | 검증 10일 greedy 목적함수 최소 체크포인트 | 동일 |

## 6. 실험 설정
- **베이스라인**: FCFS(= Longest Waiting First: 빈 차량이 호출을 고르는 구조에서는 두 규칙이 같은 호출을 선택), Nearest, Threshold60(평소 Nearest, 60분 초과 대기자가 있으면 그 사람 우선), **고정 β 규칙**(검증기간으로 튜닝: λ=0 → β=0.1, λ=2 → β=0.2)
- **평가**: 테스트 61일 × 5 seeds. 휴리스틱은 시뮬레이션 seed, RL은 학습 seed가 다르며 날짜별 시뮬레이션 seed는 모든 정책에 공통입니다.
- **지표**: 평균·P95·최대 대기, 60분 초과 비율, 60분 초과분 평균, 자치구별 평균 대기의 최댓값과 변동계수, 빈차 접근시간
- **신뢰구간**: seed별 61일 평균 5개에 대한 t-분포 95% CI(df=4). 정책 간 차이는 같은 (seed, 날짜)끼리 짝지은 쌍대 차이의 95% CI입니다.

## 7. 실행 방법

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

# 1) 데이터 (약 340MB) + 행정동 경계
.venv\Scripts\python scripts\download_data.py
#    행정동 경계: data/external/HangJeongDong_ver20250701.geojson
#    https://raw.githubusercontent.com/vuski/admdongkor/master/ver20250701/HangJeongDong_ver20250701.geojson
# 2) 탐색 분석 / 전처리
.venv\Scripts\python scripts\eda_structure.py
.venv\Scripts\python scripts\eda_definitions.py
.venv\Scripts\python scripts\preprocess.py
# 3) 시뮬레이터 테스트 · 보정 · 검증
.venv\Scripts\python scripts\test_sim.py
.venv\Scripts\python scripts\validate_sim.py
.venv\Scripts\python scripts\select_static.py
# 4) 학습 (16코어 CPU 기준 본 실험 약 20분, 하이퍼파라미터 실험 약 40분)
.venv\Scripts\python scripts\run_experiments.py main
.venv\Scripts\python scripts\run_experiments.py hparam
.venv\Scripts\python scripts\run_experiments.py direct
# 5) 테스트 평가 · 분석 · 그림
.venv\Scripts\python scripts\evaluate_test.py --model "DQN=models/B_main_dqn_s*.pt" --model "Double DQN=models/B_main_ddqn_s*.pt" --model "Fair DDQN (λ=2)=models/B_main_fair_s*.pt" --model "Direct DDQN (A)=models/A_direct_s*.pt"
.venv\Scripts\python scripts\analyze.py
.venv\Scripts\python scripts\plot_training.py
# 6) 성능 상한 (사후 오라클, 시뮬레이션 약 2.6만 회, 16코어 약 15분)
.venv\Scripts\python scripts\oracle_bound.py
```

학습된 모델 불러오기:
```python
from atrl.dqn import DQNAgent
agent, meta = DQNAgent.load("models/B_main_fair_s0.pt")   # meta: λ, τ, α, 선택된 에피소드 등
```

## 8. 저장소 구조
```
src/atrl/   data.py(로딩) geo.py(행정동 좌표) sim.py(시뮬레이터) control.py(정식화 B)
            dqn.py(DQN/DDQN/Dueling) policies.py(휴리스틱) evaluate.py policy_eval.py plotstyle.py
scripts/    다운로드 · EDA · 전처리 · 검증 · 학습 · 평가 · 그림 스크립트
results/    집계 결과(md/csv) — 개별 이용 기록 없음
figures/    그림
models/     학습된 모델(.pt)
logs/       학습 곡선 CSV
report/     PPT 보고서
```

## 9. 연구 윤리
- 실제 데이터와 시뮬레이션 결과를 구분해 표기합니다(그림 제목에 "실제 데이터" / "시뮬레이션" 명시).
- 관측되지 않은 차량 상태와 이동시간은 가정 A1~A4로 공개합니다.
- 장애유형은 상태·정책 어디에도 사용하지 않습니다.
- RL이 휴리스틱보다 나쁜 결과(정식화 A)도 그대로 보고합니다.
- 시뮬레이션에서의 개선은 실제 운영 효과가 아닙니다. 특히 저녁 시간대 재현 오차가 있습니다.
- 원본 이용 기록은 게시하지 않고 코드, 다운로드 방법, 집계 결과만 게시합니다.

## 10. AI 도구 사용 표기
이 프로젝트는 AI 코딩 도우미 **Claude Code (Anthropic, Claude Opus 모델)** 를 사용해 진행했습니다.

| 구분 | 내용 |
|---|---|
| 제출자가 정한 것 | 연구 주제와 연구 질문(RQ1~RQ3), 사용할 공공데이터, 실험 설계 방향(베이스라인·알고리즘·seed·신뢰구간), 연구 윤리 원칙, 결과 해석과 추가 분석(성능 상한 분석 등) 요청 |
| AI 도구가 작성한 것 | 데이터 다운로드·전처리 코드, 시뮬레이터, DQN 계열 알고리즘 구현, 학습·평가·분석 스크립트, 그래프, PPT 생성 스크립트, README 초안 |
| 검증 방법 | 시뮬레이터 단위 테스트(`scripts/test_sim.py`: 보상 합 = 목적함수, β=0 정책 = Nearest), 실제 대기시간 통계와의 비교 검증(`scripts/validate_sim.py`), 테스트 결과 재계산 검산(`scripts/oracle_bound.py`), 렌더링한 슬라이드 확인 |

- AI가 작성한 코드와 결과는 제출자가 검토했으며, 보고서의 모든 수치는 이 저장소의 코드로 재현할 수 있습니다.
- git 커밋 기록의 `Co-Authored-By: Claude` 표기도 AI 도구의 참여를 나타냅니다.
