# PPO vs SAC on MuJoCo locomotion

This repository holds the code for Part 2 of a reinforcement learning course project (PhD AI 830). It compares PPO, which is on-policy, with Soft Actor-Critic (SAC), which is off-policy and was implemented from scratch here. The comparison runs on three Gymnasium MuJoCo tasks: **HalfCheetah-v5**, **Hopper-v5** and **Walker2d-v5**. Both algorithms use one evaluation protocol, and the study measures final return, sample efficiency, compute cost and stability across seeds.

* Slides with speaker notes: [`slides/PPO_vs_SAC_Part2.pptx`](slides/PPO_vs_SAC_Part2.pptx)
* Demo video: [`videos/demo_reel.mp4`](videos/demo_reel.mp4)
* All figures and tables: [`figures/`](figures/)

## Results

All runs last 1M environment steps. Every 10k steps, the policy is evaluated over 10 deterministic episodes on separate evaluation seeds. The reported score is the interquartile mean (IQM) with a stratified bootstrap 95% CI.

| Env | Algo | Seeds | Final IQM [95% CI] | Success | Steps to threshold |
|---|---|---|---|---|---|
| HalfCheetah | PPO | 5 | 1,805 [1,761, 1,873] | 0% | – |
| HalfCheetah | SAC | 3 | **10,607** [9,287, 11,569] | 100% | 50k |
| Hopper | PPO | 5 | 2,995 [1,861, 3,646] | 100% | 170k |
| Hopper | SAC | 3 | **3,043** [2,454, 3,437] | 100% | 150k |
| Walker2d | PPO | 5 | 3,137 [1,287, 4,774] | 80% | 390k |
| Walker2d | SAC | 2 | **4,210** [4,185, 4,235] | 100% | 325k |

The success thresholds come from Part 1: 3,000 for HalfCheetah and 2,500 for Hopper and Walker2d.

![learning curves](figures/learning_curves_steps.png)

**Hypotheses from the Part 1 plan**

| | Prediction | Outcome |
|---|---|---|
| H1 | SAC beats PPO at 300k and 1M steps, with the largest gap on HalfCheetah | **Supported.** SAC is ahead on all 3 envs, and the gap is +488% on HalfCheetah. Only the HalfCheetah gap is significant (Welch p = 0.006). |
| H2 | PPO is at least 4× cheaper per step, so the gap narrows per CPU-hour | **Supported.** On the same Kaggle CPU, SAC is 14.5× slower per step (9.94 vs 0.68 h per 1M steps). PPO gets more return per CPU-hour on every env. |
| H3 | PPO has lower across-seed variance on Hopper and Walker2d | **Not supported.** PPO varied more across seeds (CV 0.34 / 0.55 vs 0.17 / 0.01), and one PPO Walker2d seed never learned to walk. SAC had more large drops within a run on Hopper. |
| H4 | Auto-tuned α matches or beats fixed α = 0.2 | **Not tested.** The compute budget ran out (see below). |

**Validation.** At 200k steps on HalfCheetah, this SAC scores 6,340 and 6,979, against 6,354 and 7,785 for Stable-Baselines3 SAC. The learning curves match ([`figures/compute_and_validation.png`](figures/compute_and_validation.png)).

**Demo.** PPO's HalfCheetah policy flips onto its back and runs upside down. This local optimum explains its plateau around 1,800.

## Changes from the Part 1 plan

* **Compute.** All training moved to Kaggle: PPO on CPU sessions and SAC on free T4 GPUs. A SAC run took about 12 h on the laptop and made it unusable, and Colab kept disconnecting. Kaggle sessions stop after 12 h, so both trainers can stop gracefully and resume (`--resume`, `--stop-file`), and `scripts/run_queue.py` is a time-budgeted job queue.
* **Seeds.** SAC has 3 seeds on HalfCheetah and Hopper and 2 on Walker2d; PPO has all 5. One Kaggle session did not load the previous session's saved state and repeated that session, which cost 11 of the 30 weekly GPU hours. It reproduced every eval return exactly, which shows that runs are deterministic given the seed. Part 1 named 3 seeds as the contingency.
* **Entropy ablation (H4).** Not run, because no budget was left.
* **Statistics.** The IQM bootstrap is implemented in `analysis/stats.py`, because `rliable` is incompatible with current dependencies.
* **SAC action clipping.** SAC runs without Gymnasium's `ClipAction`, which turns the action space into an infinite box. The policy's tanh output is already bounded.

## Repository layout

```
common/      environment wrappers (obs normalisation, reward scaling), evaluation, logging, seeding, graceful stop
ppo/         PPO: config, actor-critic network, rollout buffer, update, train.py
sac/         SAC: config, networks (tanh-Gaussian actor, twin Q), replay buffer, update, train.py
scripts/     run_queue.py (experiment grid), benchmark_speed.py, validate_sb3.py, random_baseline.py, record_demo.py
analysis/    aggregate.py, stats.py (IQM + bootstrap CI, Welch), plots.py, tables.py
kaggle/      notebooks used to run the grid on Kaggle (CPU: PPO + benchmark, GPU: SAC + validation)
results/     per-run eval.csv / train.csv / episodes.csv / config.json / done.json + checkpoints (100k, 300k, 1M, final)
figures/     generated plots and tables (csv + md)
videos/      demo clips rendered from the checkpoints
slides/      make_slides.py and the generated deck
tests/       pytest tests (maths, buffers, wrappers, stop/resume end to end)
```

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q                         # 25 tests, about 1 minute
```

## Reproducing

Every figure, table, video and slide can be regenerated from `results/` alone:

```bash
python -m analysis.tables         # figures/table_*.md / .csv and the H1-H4 verdicts
python -m analysis.plots          # figures/*.png
python -m scripts.record_demo     # videos/*.mp4 (renders the saved checkpoints)
python -m slides.make_slides      # slides/PPO_vs_SAC_Part2.pptx
```

Training a single run:

```bash
python -m ppo.train --env Hopper-v5 --seed 1 --total-steps 1000000
python -m sac.train --env Hopper-v5 --seed 1 --total-steps 1000000 --device cuda
```

To train the full grid, use the queue. It skips finished runs and resumes paused ones:

```bash
python -m scripts.run_queue --where all --workers 4 --budget-hours 11.3
```

On Kaggle, import `kaggle/run_cpu.ipynb` (accelerator: None) or `kaggle/run_gpu.ipynb` (accelerator: GPU T4 ×2), turn Internet on, and use **Save Version → Save & Run All**. To continue a session, attach the previous version's output as an input.

## References

* Agarwal et al. (2021). Deep RL at the edge of the statistical precipice. *NeurIPS*.
* Fujimoto, van Hoof & Meger (2018). Addressing function approximation error in actor-critic methods. *ICML*.
* Haarnoja et al. (2018). Soft actor-critic. *ICML*; and Soft actor-critic algorithms and applications. arXiv:1812.05905.
* Henderson et al. (2018). Deep reinforcement learning that matters. *AAAI*.
* Raffin et al. (2021). Stable-Baselines3. *JMLR*.
* Schulman et al. (2016). High-dimensional continuous control using GAE. *ICLR*; (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
* Todorov, Erez & Tassa (2012). MuJoCo. *IROS*.

## AI use disclosure

The author used **Claude** (Anthropic), through Claude Code, as an assistant on this project:

* writing and debugging code: the SAC implementation, the stop/resume logic, the job queue, the analysis scripts, the demo renderer and the slide generator;
* operating the Kaggle notebooks in the browser and monitoring the runs;
* drafting the slide text, speaker notes and this README.

The author reviewed, checked and understands all code, results and text. The numbers come from the logged runs in `results/` and are produced by the scripts above.
