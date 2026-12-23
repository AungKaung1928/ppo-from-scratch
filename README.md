# ppo-from-scratch

PPO written from scratch on a hand-written cart-pole, measured against an LQR controller solved in closed form: both reach 500.0, but PPO spends 62,144 environment steps (median, 16 seeds) and its recovery basin is half the LQR's.

<img src="docs/ablation.png" width="720" alt="Steps to the return threshold per PPO ablation, median and IQR over 16 seeds: baseline 62.1k, no advantage normalisation 64.9k, no GAE 68.9k, no ratio clipping at least 140.7k with 8/16 solved">

| method | metric | value | condition |
|---|---|---|---|
| sign-projected LQR | mean return, 100 consecutive episodes | **500.0** | 0 environment steps, steps-to-threshold 0 |
| PPO baseline (discrete) | steps-to-threshold, median | **62,144** | IQR [60,442, 63,448], 16/16 solved, 150k budget |
| **no ratio clipping** | steps-to-threshold, median | **≥140,736 (≥2.26x)** | **8/16** solved, p 0.0001 |
| LQR vs PPO basin | critical `theta_dot0` | **2.169** vs 1.082 rad/s | PPO median over 16 seeds, best 2.004 |
| PPO continuous (Gaussian) | steps-to-threshold, median | **63,748** | IQR [62,008, 65,636], 16/16; 2.6% over discrete, not resolved (p 0.12) |

Ratio clipping matters most: without it 8 of 16 seeds solve, at 2.26x the steps or more. GAE is worth about 11% of the steps (p 0.0007); advantage normalisation is not resolved (p 0.054). The basin gap is the negative finding. No gymnasium, no RL library, no scipy. Every table, the ablations and the MuJoCo step: [docs/DETAILS.md](docs/DETAILS.md). Walkthrough: https://aungkaung1928.github.io/projects/ppo-from-scratch.html

Corrected 2026-12-23: this said "only ratio clipping matters" and gave 145,368 steps (2.34x) without it. The repo's own no-GAE result contradicts the first; the second averaged a real run with the placeholder for unsolved runs.

Corrected 2026-12-24: this said that continuous actions cost 2.6 % more steps. A permutation test between the two sets of 16 seeds gives p 0.12, so 16 seeds do not show a difference.

## Quick start

Linux, Python 3.10+ (Ubuntu: the `python3-venv` package), CPU only, one core.

```bash
git clone <this repo URL>
cd ppo-from-scratch
python3 -m venv .venv && . .venv/bin/activate                       # first time only
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu   # first time only; 2.14.0 repeats the committed seed 0 run (61,024 steps), 2.16.0 gave 60,248
pip install -r requirements.txt                                     # first time only
python lqr.py              # LQR baseline, ~5 s on an idle core: 866 Riccati sweeps, 7 checks
python ppo.py --seed 0     # one 150k-step PPO run, ~11 s on an idle core, greedy eval 500.0
python test_readme.py      # README numbers vs runs/*.json, prints 'all passed'
```

Seed study, ablations, basin comparison and the MuJoCo step: [docs/DETAILS.md#running](docs/DETAILS.md#running).

## How it works

1. `cartpole.py`: the plant in numpy, checked against an independent Lagrangian solve to 2.6e-15.
2. `lqr.py`: linearise, iterate the Riccati recursion, project the gain onto two actions.
3. `ppo.py`: PPO with GAE, ratio clipping and advantage normalisation; `study.py` runs 16 seeds per ablation.
4. `compare.py`: the largest initial velocity each controller recovers from.

The trained policies (`.pt`) are not in git, so train before the two commands that load them. Both training lines also rewrite tracked JSON files; `git checkout runs` restores those and keeps the `.pt` files.

```bash
python study.py --mode seeds                  # all 16 seeds, for: python compare.py
python ppo.py --seed 0 --out runs/study       # one seed, for: python visualize.py --controller ppo
```

`visualize.py` also needs `pip install mujoco` (and `matplotlib` for `--record`).

## License

MIT, see LICENSE.
