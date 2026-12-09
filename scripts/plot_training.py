"""Learning curves (validation objective vs episode) and RL policy interpretation.

Usage: python scripts/plot_training.py
  - figures/learning_curves_B.png : main Formulation-B runs, mean ± range over seeds
  - figures/learning_curves_A.png : Formulation-A (direct selection) diagnostic runs
  - figures/policy_beta_by_hour.png : beta chosen by trained agents, by hour (test days)
"""
import glob
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.control import BETAS, PriorityControlEnv
from atrl.data import PROCESSED, ROOT
from atrl.dqn import DQNAgent
from atrl.plotstyle import INK2, NEUTRAL, SERIES, setup
from atrl.sim import TravelModel, load_days

plt = setup()
FIG = ROOT / "figures"
MAIN = json.loads((ROOT / "results" / "main_runs.json").read_text(encoding="utf-8"))  # label -> run prefix
SKIP_BETA = "--no-beta" in sys.argv
split = json.loads((PROCESSED / "split.json").read_text())
alpha = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]
tm = TravelModel()


def same_days_static():
    """Static rules on EXACTLY the validation days/seeds used during training (train_control.py / train.py)."""
    from atrl.control import PriorityControlEnv as PCE
    from atrl.evaluate import evaluate, objective
    from atrl.policies import nearest
    vb = split["val"][:: max(1, len(split["val"]) // 10)][:10]
    va = split["val"][:: max(1, len(split["val"]) // 8)][:8]
    dd = load_days(set(vb) | set(va))
    out = {}
    for a, beta, lab in ((0, 0.0, "Nearest"), (2, 0.1, "Static β=0.1"), (3, 0.2, "Static β=0.2")):
        w = []
        for k, d in enumerate(vb):
            env = PCE(dd[d], tm, alpha=alpha, seed=999 + k)
            s = env.reset()
            while s is not None:
                s, *_ = env.step(a)
            w.append(env.waits())
        out[lab] = (np.mean([objective(x, 0, 60) for x in w]), np.mean([objective(x, 2, 60) for x in w]))
    res = evaluate(nearest, {d: dd[d] for d in va}, tm, alpha, seed=999)
    out["A_nearest"] = float(np.mean([r["mean_wait"] for r in res]))
    return out


REF = same_days_static()


def curves(prefix):
    out = []
    for f in sorted(glob.glob(str(ROOT / "logs" / f"{prefix}_s*.csv"))):
        d = pd.read_csv(f).dropna(subset=["val_objective"])
        out.append(d.set_index("episode").val_objective.rename(Path(f).stem))
    return pd.concat(out, axis=1) if out else None


# ---- Formulation B learning curves
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, lam_key, title in ((axs[0], "objective_l0", "목적: 평균 대기 (λ=0)"), (axs[1], "objective_l2", "목적: 형평성 포함 (λ=2)")):
    for j, (label, prefix) in enumerate(MAIN.items()):   # colour fixed per method across figures
        c = curves(prefix)
        if c is None:
            continue
        is_fair = "λ=2" in label or "Fair" in label
        if is_fair != (lam_key == "objective_l2"):
            continue
        x = c.index + 1
        ax.fill_between(x, c.min(axis=1), c.max(axis=1), color=SERIES[j], alpha=0.15, lw=0)
        ax.plot(x, c.mean(axis=1), color=SERIES[j], label=f"{label} (seed {c.shape[1]}개 평균, 음영=범위)")
    for pol, ls in (("Nearest", ":"), ("Static β=0.1", "--"), ("Static β=0.2", "-.")):
        ax.axhline(REF[pol][0 if lam_key == "objective_l0" else 1], color=NEUTRAL, ls=ls, lw=1.2,
                   label=f"{pol} (동일 검증 10일)")
    ax.set(xlabel="학습 에피소드 (1 에피소드 = 하루)", ylabel="검증 목적함수 (분/건)", title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
fig.suptitle("정식화 B 학습 곡선 — 검증 10일 greedy 평가", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "learning_curves_B.png")

# ---- Formulation A diagnostics
fig, ax = plt.subplots(figsize=(7.5, 4))
diag = {"pilot_ddqn": "기본 (γ=0.98, ε=0.2)", "diag_eps": "낮은 ε + 시연 10일",
        "diag_duel": "Dueling", "diag_combo_lr": "Dueling+γ0.9+낮은ε+lr1e-4"}
for j, (k, lab) in enumerate(diag.items()):
    f = ROOT / "logs" / f"{k}_s0.csv"
    if f.exists():
        d = pd.read_csv(f).dropna(subset=["val_mean_wait"])
        ax.plot(d.episode + 1, d.val_mean_wait, "-o", ms=4, color=SERIES[j], label=lab)
ax.axhline(REF["A_nearest"], color=NEUTRAL, ls=":", lw=1.2, label="Nearest (동일 검증 8일)")
ax.set_yscale("log")
ax.set(xlabel="학습 에피소드", ylabel="검증 평균 대기 (분, 로그)", title="정식화 A (후보 직접 선택) — 학습 불안정")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
fig.savefig(FIG / "learning_curves_A.png")
if SKIP_BETA:
    sys.exit(0)

# ---- policy interpretation: beta by hour on test days
days = load_days(set(split["test"]))
fig, ax = plt.subplots(figsize=(7.5, 4))
rows = []
j = 0
for label, prefix in MAIN.items():
    paths = sorted(glob.glob(str(ROOT / "models" / f"{prefix}_s*.pt")))
    if not paths or "DQN" not in label:
        continue
    hb = []
    for path in paths:
        agent, meta = DQNAgent.load(path)
        for k, (ds, day) in enumerate(sorted(days.items())):
            env = PriorityControlEnv(day, tm, alpha=alpha, tau=meta["tau"], lam=meta["lam"], seed=k,
                                     window=meta.get("window", 15.0))
            s = env.reset()
            while s is not None:
                h = int(env.tw // 60)
                a = agent.act(s, greedy=True)
                if h < 24:
                    hb.append((h, BETAS[a], Path(path).stem))
                s, *_ = env.step(a)
    hb = pd.DataFrame(hb, columns=["hour", "beta", "run"])
    prof = hb.groupby(["run", "hour"]).beta.mean().unstack(0)
    ax.plot(prof.index, prof.mean(1), "-o", ms=4, color=SERIES[j], label=label)
    ax.fill_between(prof.index, prof.min(1), prof.max(1), color=SERIES[j], alpha=0.12, lw=0)
    prof.mean(1).rename(label).to_frame().T.to_csv(ROOT / "results" / f"beta_by_hour_{prefix}.csv")
    j += 1
dem = pd.Series(np.concatenate([d.act for d in days.values()]) // 60).value_counts().sort_index()
ax2_scale = 0.5 / dem.max()
ax.bar(dem.index, dem.values * ax2_scale, color=NEUTRAL, alpha=0.25, width=0.8, label="호출량 (상대 크기)")
ax.set(xlabel="시간대", ylabel="선택한 β (평균)", title="학습된 정책의 시간대별 우선순위 β (테스트 61일)",
       xticks=range(0, 24, 2))
ax.legend(fontsize=8, loc="upper left")
fig.savefig(FIG / "policy_beta_by_hour.png")
print("done")
