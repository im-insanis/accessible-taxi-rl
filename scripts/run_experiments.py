"""Run every reported training experiment with a bounded process pool.

Usage:
  python scripts/run_experiments.py main      # 3 algorithms x 5 seeds (Formulation B)
  python scripts/run_experiments.py hparam    # sensitivity: 3 seeds per setting
  python scripts/run_experiments.py direct    # Formulation A (direct selection) x 5 seeds
  python scripts/run_experiments.py all
Options: --jobs N (parallel processes, default 14)
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
B = "scripts/train_control.py"
A = "scripts/train.py"
EP = "--episodes 1000 --eval_every 50"

GROUPS = {
    "main": [(B, f"--name main_dqn --double 0 --lam 0 {EP}", range(5)),
             (B, f"--name main_ddqn --double 1 --lam 0 {EP}", range(5)),
             (B, f"--name main_fair --double 1 --lam 2 {EP}", range(5))],
    "hparam": [(B, f"--name hp_lam0.5 --double 1 --lam 0.5 {EP}", range(3)),
               (B, f"--name hp_lam1 --double 1 --lam 1 {EP}", range(3)),
               (B, f"--name hp_lam5 --double 1 --lam 5 {EP}", range(3)),
               (B, f"--name hp_tau45 --double 1 --lam 2 --tau 45 {EP}", range(3)),
               (B, f"--name hp_tau90 --double 1 --lam 2 --tau 90 {EP}", range(3)),
               (B, f"--name hp_lr1e-3 --double 1 --lam 0 --lr 1e-3 {EP}", range(3)),
               (B, f"--name hp_win30 --double 1 --lam 0 --window 30 {EP}", range(3)),
               (B, f"--name hp_nstep4 --double 1 --lam 0 --nstep 4 {EP}", range(3)),
               (B, f"--name hp_dueling --double 1 --dueling 1 --lam 0 {EP}", range(3))],
    "direct": [(A, "--name A_direct --double 1 --dueling 1 --gamma 0.9 --eps_start 0.05 --eps_end 0.01 "
                   "--warm 10 --lr 1e-4 --lam 0 --episodes 60", range(5))],
}


def run(cmd):
    script, opts, seed = cmd
    name = opts.split("--name ")[1].split()[0]
    log = ROOT / "logs" / f"{name}_s{seed}.out"
    with open(log, "w") as f:
        r = subprocess.run([PY, "-I", script, *opts.split(), "--seed", str(seed)], cwd=ROOT,
                           stdout=f, stderr=subprocess.STDOUT)
    return name, seed, r.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=[*GROUPS, "all"])
    ap.add_argument("--jobs", type=int, default=14)
    args = ap.parse_args()
    groups = list(GROUPS) if args.group == "all" else [args.group]
    cmds = [(s, o, seed) for g in groups for (s, o, seeds) in GROUPS[g] for seed in seeds]
    (ROOT / "logs").mkdir(exist_ok=True)
    t0 = time.time()
    print(f"{len(cmds)} runs, {args.jobs} parallel", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        for name, seed, rc in ex.map(run, cmds):
            print(f"{name} s{seed} rc={rc} ({time.time()-t0:.0f}s)", flush=True)
