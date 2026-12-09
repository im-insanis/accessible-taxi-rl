# 실제 장애인콜택시 이용 데이터를 활용한 형평성 중심 강화학습 배차 최적화
**Fairness-Aware Reinforcement Learning for Accessible Taxi Dispatch Using Real-World Trip Data**

서강대학교 강화학습 프로젝트 · 120260276 이지은 (1인 팀)

서울시설공단 장애인콜택시 2025년 탑승내역 **1,729,476건**을 사용했습니다. 그중 특장차(휠체어 이용인용 리프트 차량)의 완료 운행 1,167,494건으로 하루 단위 배차 시뮬레이터를 만들고, 실제 대기시간과 비교해 보정·검증했습니다. 이 시뮬레이터에서 DQN 계열 에이전트를 학습시키고 **평균 대기시간(효율)과 장시간 대기(형평)를 함께** 평가했습니다.

- 보고서(PPT): [`report/report.pptx`](report/report.pptx)
- 학습된 모델: [`models/`](models/) (각 `.pt` 파일을 바로 내려받을 수 있음, [모델 목록](#학습된-모델-다운로드))
- 결과 요약: [`results/summary.md`](results/summary.md)

## 주요 결과

아래 값은 모두 시뮬레이션 결과입니다. 테스트 기간(2025년 11~12월, 61일)을 5 seeds로 평가했고, 평균 ± 95% 신뢰구간으로 적었습니다.

| 정책 | 평균 대기(분) | P95(분) | 최대(분) | 60분 초과분 평균(분) | 최악 자치구 평균(분) |
|---|---|---|---|---|---|
| FCFS (= Longest Waiting) | 1,614 | 7,409 | 8,316 | 1,556 | 2,499 |
| Threshold60 | 695 | 3,728 | 4,646 | 647 | 1,145 |
| Nearest | 39.5 ± 0.2 | 116.4 ± 0.7 | 305 ± 4 | 7.8 ± 0.1 | 64.0 ± 1.2 |
| 고정 β=0.1 (검증기간에 λ=0 기준으로 선택) | 39.2 ± 0.1 | 100.1 ± 0.8 | 217 ± 4 | 5.6 ± 0.1 | 55.4 ± 0.6 |
| 고정 β=0.2 (검증기간에 λ=2 기준으로 선택) | 39.9 ± 0.2 | 94.8 ± 0.7 | 195 ± 4 | 4.9 ± 0.1 | 52.4 ± 0.7 |
| DQN (λ=0) | 39.7 ± 0.3 | 104.5 ± 3.0 | 242 ± 12 | 6.3 ± 0.4 | 57.5 ± 1.5 |
| Double DQN (λ=0) | 39.6 ± 0.2 | 106.3 ± 3.1 | 239 ± 13 | 6.5 ± 0.4 | 57.1 ± 1.9 |
| **형평성 DDQN (λ=2, τ=60)** | 40.2 ± 0.2 | **96.1 ± 2.2** | 202 ± 9 | 5.1 ± 0.3 | 52.7 ± 1.4 |
| 정식화 A: Direct DDQN | 60.2 ± 20.0 | 195.6 ± 80.3 | 635 ± 125 | 23.7 ± 15.9 | 102.0 ± 42.8 |

전체 표와 정책 간 비교(같은 날짜·같은 seed끼리 뺀 차이)는 [`results/summary.md`](results/summary.md), 하이퍼파라미터 결과는 [`results/hparam.md`](results/hparam.md)에 있습니다.

![trade-off](figures/tradeoff.png)

| 질문 | 답 | 근거 (같은 날짜·같은 seed끼리 뺀 차이, 95% 신뢰구간) |
|---|---|---|
| RQ1 | **아니오** | Double DQN의 평균 대기는 Nearest와 +0.04 ± 0.13분 차이로, 유의한 차이가 없습니다. 검증기간에 고른 고정 β=0.1 규칙보다는 0.41 ± 0.14분 깁니다. 호출을 직접 고르는 정식화 A는 20.6분 더 깁니다 |
| RQ2 | **예** | Nearest는 대기열이 급격히 늘지 않는 규칙 가운데 P95가 가장 깁니다. β=0.1 규칙은 평균(−0.37 ± 0.08분)과 P95(−16.3 ± 0.4분)가 **함께** 줄었습니다. 즉 효율만 따지는 정책은 줄일 수 있는 장시간 대기를 그대로 둡니다. 반대로 선착순(FCFS)은 대기열이 급격히 늘어 모두가 더 기다립니다 |
| RQ3 | **부분적으로 예** | 형평성 DDQN은 Nearest보다 P95가 20.2 ± 2.4분 짧고 목적함수가 4.72 ± 0.61 작습니다. λ를 0, 0.5, 1, 2, 5로 키우면 P95가 106, 102, 101, 96, 94분으로 꾸준히 줄어, 보상으로 효율–형평 트레이드오프를 조절할 수 있습니다. 다만 검증기간에 고른 고정 β=0.2 규칙보다는 목적함수가 0.85 ± 0.33 커서 이 규칙을 넘지는 못했습니다 |

**학습된 정책**: λ=0으로 학습한 DQN도 호출이 몰리는 8~16시에는 β를 0.07~0.1로 낮춰 가까운 호출부터 처리하고, 한산한 저녁과 밤에는 β를 0.2~0.3으로 높여 오래 기다린 사람을 먼저 태웠습니다. 여유 있는 시간대에 오래 기다린 사람을 챙기는 방식을 따로 알려 주지 않아도 학습한 것입니다(`figures/policy_beta_by_hour.png`).

**β 조절만으로 얻을 수 있는 개선의 한계** (`scripts/oracle_bound.py`, [`results/oracle_bound.md`](results/oracle_bound.md)): 그날 결과를 미리 알고 β를 고르는 가상의 정책(오라클)과 비교했습니다. 정식화 B에서는 어떤 RL 기법도 이 오라클보다 좋을 수 없습니다.

| 정책 | 평균 대기 (고정 β=0.1과의 차이) | λ=2 목적함수 (고정 β=0.2와의 차이) |
|---|---|---|
| 날짜별 오라클 (그날 최선의 β) | −0.53 ± 0.06분 | −0.96 ± 0.23 |
| 시간대별 오라클 (00–07, 07–12, 12–18, 18–24시 구간별 최선의 β) | −0.90 ± 0.07분 | −1.69 ± 0.29 |
| 학습한 RL (Double DQN / 형평성 DDQN) | +0.41 ± 0.14분 | +0.85 ± 0.33 |

결과를 미리 알고 골라도 고정 규칙보다 2~3% 좋아지는 데 그칩니다. 오라클은 우연히 좋게 나온 결과까지 고르므로 실제로 가능한 개선은 이보다 작습니다. 따라서 PPO 같은 다른 RL 기법으로 바꿔도 β만 조절하는 구조에서는 나아질 여지가 작습니다. 더 개선하려면 빈 차를 호출이 많은 곳으로 미리 옮기는 것처럼 RL이 할 수 있는 행동을 늘려야 합니다.

**요약**: RL은 Nearest보다 장시간 대기를 줄였지만, 평균 대기와 형평 목적함수 모두에서 **검증기간에 고른 간단한 고정 규칙을 넘지 못했습니다.** 실용적으로 가장 쓸모 있는 결과는, 대기시간에 작은 가중치(β≈0.1~0.2)를 주는 것만으로 평균 대기를 거의 늘리지 않고 장시간 대기를 크게 줄일 수 있다는 점입니다. 이상은 시뮬레이션 결과이며 실제 운영 효과와는 구분해야 합니다.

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
| 서울시설공단_장애인콜택시 탑승내역 (2025) | [data.go.kr 15115859](https://www.data.go.kr/data/15115859/fileData.do) | 시뮬레이터의 호출 재현, 운행시간, 이동시간 모형, 차량 수 추정 |
| 서울시설공단_장애인콜택시 시간대별 대기시간 (2025) | [data.go.kr 15147613](https://www.data.go.kr/data/15147613/fileData.do) | 탑승내역에서 계산한 대기시간이 맞는지 확인 |
| 서울시설공단_장애인콜택시 시간대별 탑승건수 (2025) | [data.go.kr 15147614](https://www.data.go.kr/data/15147614/fileData.do) | 탑승내역의 호출 건수가 맞는지 확인 |
| 행정동 경계 (2025-07-01) | [vuski/admdongkor](https://github.com/vuski/admdongkor) | 출발지·도착지의 위치와 거리 계산 |

서울 열린데이터광장의 "장애인콜택시 일별 이용 현황"(OA-13550)은 2026년 12월에 확인했을 때 서비스가 종료되어 파일을 받을 수 없었습니다. 그래서 운행 차량 수는 탑승내역에서 직접 추정했습니다(아래 가정 A2).

**원본 이용 기록은 저장소에 올리지 않습니다.** `scripts/download_data.py`를 실행하면 공공데이터포털에서 `data/raw/`로 내려받습니다.

### 전처리 요약 (`scripts/preprocess.py`)
1. 특장차(휠체어 이용인용 리프트 차량, 전체의 81%, 24시간 운영) 운행 중 승차와 하차가 모두 기록된 **완료 운행 1,167,494건**을 사용합니다. 임차택시는 이용 자격과 운영시간(평일 주간)이 달라 제외했습니다.
2. 탑승 가능 시각 = `max(접수일시, 예정일시)` (예약 호출은 예정 시각 전에 배차할 수 없음)
3. 대기시간 = `승차일시 − 탑승 가능 시각`. 여러 정의 가운데 공식 시간대별 평균 대기시간과 가장 잘 맞았습니다(상관계수 0.98, 평균 절대오차 2.3분, [`results/eda_definitions.md`](results/eda_definitions.md)).
4. 출발·도착 행정동을 경계 중심점 좌표(km)로 바꿨습니다. 동 단위로 찾은 비율은 출발 99.4%, 도착 98.6%입니다. 행정구역 개편 전의 동 이름은 이름이 같은 계열의 동으로 대신했습니다.
5. 날짜 기준 분할: **학습 1~8월(243일) / 검증 9~10월(61일) / 테스트 11~12월(61일)**
6. **장애유형은 사용하지 않습니다.** 장애유형과 차량 종류는 거의 관련이 없었고(유형별 임차택시 비중 19~36%), 배차 기준으로 쓰면 차별이 될 수 있기 때문입니다.

## 3. 시뮬레이션 환경 (`src/atrl/sim.py`)

하루치 호출 기록을 그대로 재현하는 이산사건 시뮬레이터입니다. **실제 데이터에서 온 것과 가정한 것을 구분해** 표로 정리했습니다.

| 구성 | 실제 데이터 | 가정·추정 (근거) |
|---|---|---|
| 호출 시각·출발지·목적지 | 탑승내역 기록대로 재현 | 위치는 행정동 중심점으로 대신함 |
| 운행시간 (승차→하차) | 관측값 그대로 사용 | — |
| 빈차 이동시간 | — | **A1** 시간대별 선형식 `a_h + b_h × 직선거리`를 학습기간 운행 자료로 추정(절대오차 중앙값 약 4분). 접근시간 중앙값은 시뮬레이션 14.7분, 실제(배차→승차) 18.1분 |
| 근무 차량 수 | — | **A2** 30분 구간별 실제 최대 동시운행 대수(실제 차량 수보다 적게 잡힌 값) × α. α=0.85는 학습기간 자료로 맞춤 |
| 차량 투입 위치 | — | **A3** 차고지 정보가 없어, 그 시각 전후 1시간의 호출 출발지 중에서 무작위로 선택 |
| 취소 | — | **A4** 완료 운행만 사용(취소 호출은 운행시간 정보가 없음) |

**검증** (검증기간 9~10월, Nearest 정책, α=0.85): 평균 대기는 시뮬레이션 39.9분, 실제 41.5분입니다. P90은 81.8분과 80.6분, 60분 초과 비율은 16.4%와 19.4%입니다. 다만 일별 상관계수(0.28)와 시간대별 상관계수(0.60)는 낮습니다. 특히 **저녁(18~23시)에는 실제 대기가 시뮬레이션보다 15~25분 깁니다.** 전체 평균은 잘 맞지만 하루 안의 변동은 덜 정확합니다([`results/sim_validation.md`](results/sim_validation.md)).

## 4. MDP 설계

### 공통 비용(보상)
아직 태우지 못한 호출이 있으면, 기다리는 동안 비용이 계속 쌓입니다.

$$c(t) = \sum_{i \in \mathcal{W}(t)} \left[ 1 + \lambda \, \mathbf{1}\{ w_i(t) > \tau \} \right]$$

$$J_\lambda = \int_0^T c(t)\,dt = \sum_{i=1}^{N} \left[ w_i + \lambda \max(0,\, w_i - \tau) \right], \qquad r_k = -\frac{1}{\kappa} \int_{t_k}^{t_{k+1}} c(t)\,dt$$

여기서 $\mathcal{W}(t)$는 시각 $t$에 대기 중인 호출의 집합, $w_i$는 호출 $i$의 대기시간(분), $\tau$는 장시간 대기 기준, $\lambda$는 형평성 가중치, $t_k$는 $k$번째 결정 시각, $\kappa$는 보상 크기 조정 상수입니다.

λ=0이면 평균 대기를 줄이는 것이 목표이고, λ>0이면 τ분(기본 60분) 넘게 기다린 시간에 비용을 더 매깁니다. 탑승 시점에 한꺼번에 비용을 매기면 오래 기다린 사람을 미룰수록 유리해지는 문제가 생겨서, 기다리는 동안 비용이 쌓이는 방식으로 정했습니다. 보상의 합이 목적함수와 같다는 점은 `scripts/test_sim.py`에서 수치로 확인합니다.

### 정식화 A: 후보 직접 선택 (`scripts/train.py`)
- **결정 시점**: 빈 차가 생겼고 기다리는 호출이 있을 때(하루 약 3천 번)
- **행동**: 후보 호출 8건(가까운 순 4건 + 오래 기다린 순 4건) 중 1건 선택
- **상태**: 도시 전체 정보 8개(시각, 대기열 길이, 평균·최대 대기, τ 초과 비율, 근무 차량 수 등) + 후보별 정보 8개(접근시간, 현재 대기, 예상 탑승 시점 대기, 예상 운행시간, 주변 대기 밀도, 순위)
- 결과: 학습이 불안정했고 Nearest보다 나빴습니다.

### 정식화 B: 우선순위 제어 (`src/atrl/control.py`, **주 실험**)
- **결정 시점**: 15분마다(하루 약 96번)
- **행동**: 도시 전체에 적용할 우선순위 가중치 β를 {0, 0.05, 0.1, 0.2, 0.3, 0.5} 중에서 고릅니다. 빈 차는 `접근시간 − β × 대기시간`이 가장 작은 호출을 태우러 갑니다. β=0이면 Nearest와 같습니다.
- **상태** (값 12개): 시각(sin, cos), 주말 여부, 대기열 길이, 평균·최대 대기, τ 초과 비율, 근무 차량 수, 30분 뒤 근무 차량 수 변화, 최근 30분 호출 수, 빈 차 수, 직전 β
- **할인**: 결정 시점 사이에 흐른 시간(분)만큼 할인합니다(SMDP). γ는 분당 0.993(15분에 0.90)입니다.

## 5. 알고리즘 (`src/atrl/dqn.py`, 직접 구현)

| 항목 | 정식화 A | 정식화 B |
|---|---|---|
| Q-네트워크 | 모든 후보에 같은 MLP 적용 `f([전체, 후보])` 128-128 (Dueling) | `f([상태, onehot(행동)])` 64-64 |
| 알고리즘 | Double DQN + Dueling | DQN / Double DQN / 형평성 DDQN(λ=2) |
| 학습률 · 배치 · 버퍼 | 1e-4 · 256 · 300k | 3e-4 · 64 · 100k |
| 타깃 네트워크 갱신 | 2,000회 갱신마다 | 500회 갱신마다 |
| 탐색 ε | 0.05→0.01, 먼저 Nearest로 10일을 돌려 버퍼를 채움 | 1.0→0.05 (학습 전반 50% 동안 선형 감소) |
| 학습량 | 60일(결정 약 18만 번) | 1,000일(결정 약 9.6만 번) |
| 손실 · 기울기 제한 | Huber · 기울기 크기 10 이하 | Huber · 기울기 크기 10 이하 |
| 모델 선택 | 검증 10일 목적함수가 가장 좋은 체크포인트 | 동일 |

## 6. 실험 설정
- **베이스라인**: FCFS(= Longest Waiting First. 빈 차가 호출을 고르는 구조에서는 두 규칙이 같은 호출을 고릅니다), Nearest, Threshold60(평소에는 Nearest, 60분 넘게 기다린 호출이 있으면 그 호출 우선), **고정 β 규칙**(검증기간에 선택: λ=0은 β=0.1, λ=2는 β=0.2)
- **평가**: 테스트 61일 × 5 seeds. 휴리스틱은 시뮬레이션 seed를, RL은 학습 seed를 바꿨습니다. 날짜별 시뮬레이션 seed는 모든 정책에 똑같이 적용했습니다.
- **지표**: 평균·P95·최대 대기, 60분 초과 비율, 60분 초과분 평균, 자치구별 평균 대기의 최댓값과 변동계수, 빈차 접근시간
- **신뢰구간**: seed별 61일 평균 5개로 t-분포 95% 신뢰구간(자유도 4)을 구했습니다. 정책 간 차이는 같은 seed, 같은 날짜끼리 뺀 값의 95% 신뢰구간입니다.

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
# 6) β 조절의 개선 한계 (오라클 비교, 시뮬레이션 약 2.6만 회, 16코어 약 15분)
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
results/    집계 결과(md/csv). 개별 이용 기록은 없음
figures/    그림
models/     학습된 모델(.pt)
logs/       학습 곡선 CSV
report/     PPT 보고서
```

## 9. 연구 윤리
- 실제 데이터와 시뮬레이션 결과를 구분해 적습니다(그림 제목과 슬라이드에 "실제 데이터", "시뮬레이션"을 표시).
- 데이터에 없는 차량 상태와 이동시간은 어떻게 가정했는지(A1~A4) 밝힙니다.
- 장애유형은 상태·정책 어디에도 사용하지 않습니다.
- RL이 휴리스틱보다 나쁜 결과(정식화 A)도 그대로 보고합니다.
- 시뮬레이션에서 좋아진 것이 실제 운영에서도 좋아진다는 뜻은 아닙니다. 특히 저녁 시간대는 시뮬레이터가 실제와 잘 맞지 않습니다.
- 원본 이용 기록은 올리지 않고 코드, 내려받는 방법, 집계 결과만 올립니다.

## 10. AI 도구 사용 표기
이 프로젝트는 AI 코딩 도구 **Claude Code (Anthropic)** 를 사용해 진행했습니다.

| 구분 | 내용 |
|---|---|
| 제출자가 정한 것 | 연구 주제와 연구 질문(RQ1~RQ3), 사용할 공공데이터, 실험 설계 방향(베이스라인·알고리즘·seed·신뢰구간), 연구 윤리 원칙, 결과 해석, 추가 분석(오라클 비교 등) 요청 |
| AI 도구가 작성한 것 | 데이터 다운로드·전처리 코드, 시뮬레이터, DQN 계열 알고리즘 구현, 학습·평가·분석 스크립트, 그래프, PPT 생성 스크립트, README 초안 |
| 검증 방법 | 시뮬레이터 단위 테스트(`scripts/test_sim.py`: 보상 합 = 목적함수, β=0 정책 = Nearest), 실제 대기시간 통계와 비교(`scripts/validate_sim.py`), 테스트 결과를 다시 계산해 대조(`scripts/oracle_bound.py`), 슬라이드 화면 확인 |

- AI가 작성한 코드와 결과는 제출자가 검토했으며, 보고서의 모든 수치는 이 저장소의 코드로 재현할 수 있습니다.
- git 커밋 기록의 `Co-Authored-By: Claude` 표시도 AI 도구를 사용했다는 뜻입니다.
