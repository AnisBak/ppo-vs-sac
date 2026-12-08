"""
Build the Part 2 slide deck (16:9, speaker notes on every slide) from figures/ and videos/.

    python -m slides.make_slides        # -> slides/PPO_vs_SAC_Part2.pptx

Numbers in the text come from figures/table_*.csv (python -m analysis.tables).
The bottom-right corner of content slides is kept light so a ScreenPal webcam bubble fits there.
"""
import os

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
VID = os.path.join(ROOT, "videos")
OUT = os.path.join(ROOT, "slides", "PPO_vs_SAC_Part2.pptx")

NAVY, RED, BLUE, GREY, LIGHT = (RGBColor(0x1B, 0x26, 0x3B), RGBColor(0xD6, 0x27, 0x28), RGBColor(0x1F, 0x77, 0xB4),
                                RGBColor(0x55, 0x5B, 0x66), RGBColor(0xF2, 0xF4, 0xF7))
W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
TOTAL = 16
_n = [0]


def _text(slide, x, y, w, h, paras, size=20, color=NAVY, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras if isinstance(paras, list) else [paras]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        run = para.add_run()
        run.text = p
        run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(size), bold, color, "Calibri"
    return tb


def _bullets(slide, x, y, w, h, items, size=20):
    """items: str or (str, level). Level-1 items are smaller and grey."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        text, lvl = (it, 0) if isinstance(it, str) else it
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(8 if lvl == 0 else 4)
        run = para.add_run()
        run.text = ("•  " if lvl == 0 else "–  ") + text
        run.font.name = "Calibri"
        run.font.size = Pt(size if lvl == 0 else size - 3)
        run.font.color.rgb = NAVY if lvl == 0 else GREY
        if lvl:
            para.level = 1
    return tb


def slide(title, section, notes):
    _n[0] += 1
    s = prs.slides.add_slide(BLANK)
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(1.05))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    _text(s, Inches(0.5), Inches(0.18), Inches(10.5), Inches(0.8), title, size=30, color=RGBColor(255, 255, 255),
          bold=True)
    _text(s, Inches(9.8), Inches(0.33), Inches(3.2), Inches(0.5), section, size=14,
          color=RGBColor(0xC8, 0xD0, 0xDC), align=PP_ALIGN.RIGHT)
    _text(s, Inches(0.5), Inches(7.05), Inches(4), Inches(0.35), f"{_n[0]} / {TOTAL}", size=11, color=GREY)
    s.notes_slide.notes_text_frame.text = notes
    return s


def pic(s, name, x, y, w=None, h=None):
    path = os.path.join(FIG, name)
    return s.shapes.add_picture(path, x, y, width=w, height=h)


def box(s, x, y, w, h, title, lines, color=BLUE, size=17):
    r = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    r.fill.solid()
    r.fill.fore_color.rgb = LIGHT
    r.line.color.rgb = color
    r.line.width = Pt(2)
    r.adjustments[0] = 0.08
    _text(s, x + Inches(0.2), y + Inches(0.1), w - Inches(0.4), Inches(0.5), title, size=size + 3, color=color,
          bold=True)
    _bullets(s, x + Inches(0.15), y + Inches(0.65), w - Inches(0.3), h - Inches(0.7), lines, size=size)


def _cell(c, text, size, color, bold=False, fill=None):
    c.text_frame.clear()
    r = c.text_frame.paragraphs[0].add_run()
    r.text = str(text)
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
    if fill is not None:
        c.fill.solid()
        c.fill.fore_color.rgb = fill


def table(s, df, x, y, w, h, size=14, highlight_col=None, widths=None):
    rows, cols = df.shape[0] + 1, df.shape[1]
    t = s.shapes.add_table(rows, cols, x, y, w, h).table
    if widths:
        for j, wj in enumerate(widths):
            t.columns[j].width = Inches(wj)
    for j, c in enumerate(df.columns):
        _cell(t.cell(0, j), c, size, RGBColor(255, 255, 255), True, NAVY)
    for i in range(df.shape[0]):
        for j in range(cols):
            _cell(t.cell(i + 1, j), df.iat[i, j], size, NAVY, highlight_col is not None and j == highlight_col,
                  LIGHT if i % 2 == 0 else RGBColor(255, 255, 255))
    return t


# ----------------------------------------------------------------------------------------------- data
main = pd.read_csv(os.path.join(FIG, "table_main_results.csv"))
hyp = pd.read_csv(os.path.join(FIG, "table_hypotheses.csv"))


def cell(env, algo, col):
    return main[(main.env == env) & (main.algo == algo)][col].iloc[0]


# ----------------------------------------------------------------------------------------------- 1 title
_n[0] += 1
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
_text(s, Inches(0.8), Inches(2.0), Inches(11.5), Inches(1.4), "PPO vs SAC on MuJoCo Locomotion", size=46,
      color=RGBColor(255, 255, 255), bold=True)
_text(s, Inches(0.8), Inches(3.3), Inches(11.5), Inches(1.0),
      "A controlled comparison of on-policy and off-policy deep RL: sample efficiency, compute cost and stability",
      size=24, color=RGBColor(0xC8, 0xD0, 0xDC))
_text(s, Inches(0.8), Inches(4.9), Inches(11.5), Inches(1.2),
      ["Reinforcement Learning Project, Part 2: Presentation and Demonstration", "PhD AI 830 · Reinforcement Learning",
       "Code: github.com/AnisBak/ppo-vs-sac"], size=18, color=RGBColor(0xE6, 0xE9, 0xEE))
s.notes_slide.notes_text_frame.text = (
    "(~30 s) Hello. In this presentation I report the completed version of the project I planned in Part 1: a "
    "controlled comparison of two deep reinforcement learning algorithms, PPO and SAC, on three MuJoCo robot "
    "locomotion tasks. I will cover the motivation, background, methodology, implementation and what changed from "
    "my plan, the results, a demo of the trained agents, ethical considerations, and conclusions.")

# ----------------------------------------------------------------------------------------------- 2 intro
s = slide("The problem: which algorithm should I train with?", "1 · Introduction",
          "(~60 s) The motivating question is practical. If you want a robot to learn to move with deep RL, the two "
          "default choices are PPO, an on-policy method, and SAC, an off-policy method. Published comparisons "
          "usually report return per environment step, but a student or small lab pays in compute hours. In my "
          "Week 6 project I trained PPO on HalfCheetah and it plateaued around 1,900, far below published SAC "
          "numbers. So Part 1 set the objective: implement SAC from scratch, compare it with my PPO under one "
          "controlled protocol, and measure not just return but also compute cost and stability across seeds.")
_bullets(s, Inches(0.6), Inches(1.5), Inches(7.4), Inches(5), [
    "Robot locomotion is a standard testbed for continuous-control RL",
    ("Agent observes joint angles and velocities, outputs joint torques", 1),
    ("Reward: move forward fast, stay healthy, use little energy", 1),
    "Two default algorithm families:",
    ("PPO: on-policy, cheap per step, needs many samples", 1),
    ("SAC: off-policy, reuses data, expensive per step", 1),
    "Week 6: my PPO on HalfCheetah plateaued at about 1,900",
    "Part 1 objective: a controlled PPO vs SAC comparison of return, compute cost and stability",
], size=21)
box(s, Inches(8.4), Inches(1.6), Inches(4.4), Inches(3.6), "Research question",
    ["Which algorithm gives better locomotion policies, at what compute cost, and how reliably across seeds?"],
    color=RED, size=19)

# ----------------------------------------------------------------------------------------------- 3 background
s = slide("Background: two families of policy learning", "2 · Background",
          "(~70 s) PPO, from Schulman and colleagues in 2017, improves the policy using fresh rollouts only, and "
          "clips the policy ratio so each update stays close to the previous policy. It uses generalized advantage "
          "estimation. Because it throws data away after each update it is sample-hungry, but each step is cheap. "
          "SAC, from Haarnoja and colleagues in 2018, is off-policy: it stores every transition in a replay buffer "
          "and reuses it many times. It learns twin Q-functions, a trick from TD3 by Fujimoto, and maximizes reward "
          "plus policy entropy, with the temperature alpha tuned automatically. On the methodology side, Henderson "
          "et al. showed that deep RL results vary a lot between seeds, and Agarwal et al. recommend reporting the "
          "interquartile mean with bootstrap confidence intervals, which is what I do.")
box(s, Inches(0.5), Inches(1.4), Inches(6.0), Inches(3.7), "PPO (Schulman et al., 2017)", [
    "On-policy: learn from the latest rollouts, then discard them",
    "Clipped surrogate objective keeps updates small",
    "Generalized advantage estimation (Schulman et al., 2016)",
    "Cheap per step, but sample-hungry"], color=BLUE, size=17)
box(s, Inches(6.8), Inches(1.4), Inches(6.0), Inches(3.7), "SAC (Haarnoja et al., 2018)", [
    "Off-policy: replay buffer of 1M transitions, reused",
    "Twin Q-networks to reduce overestimation (Fujimoto et al., 2018)",
    "Maximum entropy: reward + α · entropy, α auto-tuned",
    "Sample-efficient, but a gradient update every step"], color=RED, size=17)
_bullets(s, Inches(0.6), Inches(5.35), Inches(9.5), Inches(1.6), [
    "Evaluation practice: results vary strongly across seeds (Henderson et al., 2018)",
    "→ report the interquartile mean (IQM) with bootstrap 95% CIs (Agarwal et al., 2021)"], size=18)

# ----------------------------------------------------------------------------------------------- 4 environments / MDP
s = slide("Environments and MDP design", "3 · Methodology",
          "(~60 s) I used three Gymnasium MuJoCo v5 tasks. HalfCheetah is a 2D running robot that cannot fall, so it "
          "isolates speed. Hopper is a one-legged hopper and Walker2d a two-legged walker; both terminate when the "
          "robot falls, which makes learning harder. The state is joint positions and velocities, 17 or 11 numbers, "
          "and the action is a torque per joint, 6 or 3 numbers in minus one to one. I kept the standard reward: "
          "forward velocity, plus a healthy bonus for staying upright, minus a control cost. I did not shape the "
          "reward, because the comparison should be on the standard benchmark. The success thresholds come from "
          "Part 1: 3,000 for HalfCheetah and 2,500 for Hopper and Walker2d.")
df = pd.DataFrame({"": ["State (obs)", "Action (torques)", "Episode ends", "Success threshold"],
                   "HalfCheetah-v5": ["17-dim", "6-dim, [-1, 1]", "1,000 steps only", "3,000"],
                   "Hopper-v5": ["11-dim", "3-dim, [-1, 1]", "fall or 1,000 steps", "2,500"],
                   "Walker2d-v5": ["17-dim", "6-dim, [-1, 1]", "fall or 1,000 steps", "2,500"]})
table(s, df, Inches(0.5), Inches(1.45), Inches(12.3), Inches(2.4), size=17)
box(s, Inches(0.5), Inches(4.25), Inches(8.6), Inches(2.6), "Reward (standard, unshaped)", [
    "r = forward velocity + healthy bonus − control cost",
    "Healthy bonus only for Hopper and Walker2d (staying upright)",
    "Same reward for both algorithms: the benchmark, not reward engineering, is under test"], color=NAVY, size=17)

# ----------------------------------------------------------------------------------------------- 5 protocol
s = slide("Experimental protocol and hypotheses", "3 · Methodology",
          "(~70 s) The protocol is the same for both algorithms: 1 million environment steps per run, evaluation "
          "every 10,000 steps with 10 deterministic episodes on separate evaluation seeds. The planned grid was 5 "
          "seeds per algorithm per environment, plus an entropy ablation. I report the interquartile mean of the "
          "final return with stratified bootstrap confidence intervals, success rate, steps to threshold, across-"
          "seed spread and Welch t-tests. These are my four hypotheses from Part 1: H1, SAC reaches higher return "
          "at 300k and 1M steps, with the largest gap on HalfCheetah. H2, PPO is at least four times cheaper per "
          "step, so per CPU-hour the gap narrows. H3, PPO is more stable across seeds on the tasks with falls. H4, "
          "automatic temperature is at least as good as a fixed alpha of 0.2.")
_bullets(s, Inches(0.6), Inches(1.45), Inches(6.2), Inches(5.3), [
    "1M environment steps per run, both algorithms",
    "Evaluation every 10k steps: 10 deterministic episodes, separate eval seeds",
    "Planned: 5 seeds × 3 envs × 2 algorithms + α ablation",
    "Metrics",
    ("Final-return IQM with stratified bootstrap 95% CI", 1),
    ("Success rate and steps to threshold", 1),
    ("Across-seed std, large drops, Welch t-test", 1),
    ("Compute: CPU hours per 1M steps, same machine", 1),
], size=19)
box(s, Inches(7.1), Inches(1.45), Inches(5.7), Inches(4.6), "Hypotheses (Part 1)", [
    "H1: SAC > PPO at 300k and 1M steps; largest gap on HalfCheetah",
    "H2: PPO ≥ 4× cheaper per step; gap narrows per CPU-hour",
    "H3: PPO has lower across-seed variance on Hopper and Walker2d",
    "H4: auto-tuned α matches or beats fixed α = 0.2"], color=RED, size=18)

# ----------------------------------------------------------------------------------------------- 6 implementation
s = slide("Implementation", "4 · Implementation",
          "(~70 s) Both algorithms are my own PyTorch code; no RL library is used for training. PPO is the Week 6 "
          "implementation: a two-layer 64-unit tanh actor-critic, 2,048-step rollouts, 10 epochs of minibatch 64, "
          "clipping 0.2, GAE lambda 0.95, observation normalization and reward scaling. SAC uses two-layer 256-unit "
          "ReLU networks, a tanh-squashed Gaussian policy, twin Q-networks with soft target updates, tau 0.005, a "
          "1-million-transition buffer, batch 256 and 5,000 random warm-up steps, and automatic alpha with target "
          "entropy minus the action dimension. Stable-Baselines3 is used only to validate my SAC. Everything is "
          "reproducible: seeded, with configs, CSV logs and checkpoints saved per run, and 25 unit and end-to-end "
          "tests, including stop-and-resume tests.")
df = pd.DataFrame({"": ["Networks", "Policy", "Data", "Update", "Key settings"],
                   "PPO (Week 6 code)": ["2×64 tanh actor + critic", "Gaussian, state-indep. std",
                                         "2,048-step on-policy rollouts", "10 epochs, minibatch 64",
                                         "clip 0.2, GAE λ 0.95, obs norm + reward scaling"],
                   "SAC (from scratch)": ["2×256 ReLU actor, twin Q", "tanh-squashed Gaussian",
                                          "1M replay buffer, 5k random warm-up", "1 gradient step / env step, batch 256",
                                          "τ 0.005, auto α (target entropy −|A|)"]})
table(s, df, Inches(0.5), Inches(1.4), Inches(8.6), Inches(3.7), size=15)
box(s, Inches(9.4), Inches(1.4), Inches(3.45), Inches(3.7), "Stack", [
    "Python, PyTorch", "Gymnasium 1.4 + MuJoCo", "SB3 (validation only)", "pandas, SciPy, matplotlib"],
    color=NAVY, size=16)
_bullets(s, Inches(0.6), Inches(5.35), Inches(8.6), Inches(1.6), [
    "Reproducible: fixed seeds, per-run config, CSV logs, checkpoints at 100k / 300k / 1M",
    "25 pytest tests, incl. stop-and-resume of both trainers"], size=17)

# ----------------------------------------------------------------------------------------------- 7 changes from Part 1
s = slide("Changes from the Part 1 plan, and why", "4 · Implementation",
          "(~80 s) Several things changed from the plan. First, compute: my laptop needed about 12 hours per SAC "
          "run and became unusable, and Colab disconnected, so I moved all training to Kaggle, PPO on CPU sessions "
          "and SAC on free T4 GPUs. Because Kaggle sessions stop at 12 hours, I added graceful stop-and-resume to "
          "both trainers and a time-budgeted job queue. Second, a GPU session failed to pick up the previous "
          "session's saved state and silently repeated it, which cost 11 GPU hours of the 30-hour weekly quota. The "
          "upside is that it reproduced the earlier results exactly, which confirms that runs are deterministic "
          "given the seed. Because of that budget loss, SAC has 3 seeds on HalfCheetah and Hopper and 2 on Walker2d "
          "instead of 5; 3 seeds was the contingency named in Part 1. The alpha ablation, H4, could not be run. "
          "Two smaller technical changes: I implemented the IQM bootstrap myself because the rliable library is "
          "incompatible with current dependencies, and I removed action clipping for SAC because the Gymnasium "
          "wrapper turns the action space into an infinite box.")
_bullets(s, Inches(0.6), Inches(1.4), Inches(12.2), Inches(5.6), [
    "Compute platform: laptop and Colab → Kaggle (PPO on CPU, SAC on free T4 GPUs)",
    ("Laptop: about 12 h per SAC run and unusable while training; Colab disconnected", 1),
    ("Added graceful stop/resume to both trainers + a time-budgeted job queue (12 h session limit)", 1),
    "Seeds: SAC has 3 seeds (HalfCheetah, Hopper) and 2 (Walker2d) instead of 5; PPO has all 5",
    ("A Kaggle session missed its saved state and repeated the previous session: 11 of 30 weekly GPU hours lost", 1),
    ("Side effect: it reproduced every eval return exactly, so runs are deterministic given the seed", 1),
    ("3 seeds was the contingency named in Part 1", 1),
    "Entropy ablation (H4) not run: no compute budget left",
    "IQM bootstrap implemented myself (rliable incompatible with current dependencies)",
    "SAC without action clipping: Gymnasium's ClipAction makes the action space infinite",
], size=19)

# ----------------------------------------------------------------------------------------------- 8 validation
s = slide("Validating my SAC against Stable-Baselines3", "5 · Results",
          "(~50 s) Before comparing algorithms, I checked that my SAC is correct. I trained it and the Stable-"
          "Baselines3 SAC on HalfCheetah for 200,000 steps, two seeds each, with the same evaluation protocol. "
          "Mine reached 6,340 and 6,979; SB3 reached 6,354 and 7,785. The curves overlap throughout, so my "
          "implementation behaves like the reference one. The left panel is the compute benchmark I come back to "
          "for H2.")
pic(s, "compute_and_validation.png", Inches(0.4), Inches(1.35), w=Inches(12.5))
_text(s, Inches(0.6), Inches(5.85), Inches(9.5), Inches(1.0),
      "At 200k steps: our SAC 6,340 / 6,979 vs SB3 6,354 / 7,785 → same learning curve; implementation validated",
      size=18, color=NAVY, bold=True)

# ----------------------------------------------------------------------------------------------- 9 learning curves
s = slide("Learning curves: SAC learns faster", "5 · Results",
          "(~70 s) These are the learning curves: mean over seeds with a bootstrap confidence band, PPO in blue and "
          "SAC in red, the dashed green line is the success threshold. On HalfCheetah the difference is dramatic: "
          "SAC passes 3,000 after about 50,000 steps and ends above 10,000, while PPO flattens below 2,000. On "
          "Hopper both reach the threshold, SAC a bit earlier, and both curves are noisy because the hopper falls. "
          "On Walker2d, SAC ends higher and its seeds agree closely, while PPO's band is very wide.")
pic(s, "learning_curves_steps.png", Inches(0.3), Inches(1.3), w=Inches(12.7))
_text(s, Inches(0.6), Inches(5.0), Inches(9.0), Inches(1.6), [
    f"HalfCheetah: SAC reaches 3,000 at ~{cell('HalfCheetah-v5', 'SAC', 'steps to threshold (median)')} steps; "
    "PPO never does",
    "Hopper: both reach 2,500 (SAC 150k vs PPO 170k median steps)",
    "Walker2d: SAC ends higher with tight seeds; PPO varies widely"], size=18)

# ----------------------------------------------------------------------------------------------- 10 final returns
s = slide("Final performance (IQM, 95% bootstrap CI)", "5 · Results",
          "(~70 s) This table summarizes final performance. On HalfCheetah, SAC's interquartile mean is 10,607 "
          "against 1,805 for PPO, almost six times higher, and the confidence intervals do not overlap. On Hopper "
          "they are essentially tied, about 3,000 each. On Walker2d SAC is ahead, 4,210 versus 3,137, but with "
          "only two SAC seeds and one failed PPO seed the intervals overlap. Normalized across all three tasks, SAC "
          "scores about 0.85 against 0.48 for PPO.")
df = main[["env", "algo", "seeds", "final IQM [95% CI]", "return @300k (mean)", "success rate",
           "steps to threshold (median)"]].copy()
df.columns = ["Env", "Algo", "Seeds", "Final IQM [95% CI]", "@300k", "Success", "Steps to thr."]
df["Env"] = df["Env"].str.replace("-v5", "")
df["Env"] = df["Env"].str.replace("HalfCheetah", "HalfCheetah ")
table(s, df, Inches(0.4), Inches(1.3), Inches(12.5), Inches(2.7), size=15, highlight_col=3,
      widths=[2.0, 1.0, 0.9, 3.2, 1.4, 1.4, 2.6])
pic(s, "iqm_final_return.png", Inches(0.4), Inches(4.35), w=Inches(9.2))
_text(s, Inches(9.75), Inches(4.4), Inches(3.4), Inches(2.4), [
    "SAC ≈ 6× PPO on HalfCheetah (CIs separate, Welch p = 0.006)",
    "Hopper: tie · Walker2d: SAC ahead but CIs overlap (n = 2 vs 5)"], size=17, bold=True)

# ----------------------------------------------------------------------------------------------- 11 hypotheses
s = slide("Hypotheses: what held and what did not", "5 · Results",
          "(~80 s) Now the hypotheses. H1 is supported: SAC is ahead at 300k and at 1M on every task, and the "
          "largest gap is on HalfCheetah, as predicted; only HalfCheetah is statistically significant with these "
          "seed counts. H2 is supported: on the same Kaggle CPU, SAC costs 14.5 times more per step, far beyond my "
          "4-times threshold, and per CPU-hour PPO wins on every task. H3 is not supported, the opposite happened: "
          "PPO had the larger spread across seeds, one PPO Walker2d seed never learned to walk, and two Hopper seeds "
          "got stuck near 1,600. SAC did show more large within-run drops on Hopper, so it is noisier within a run "
          "but more consistent across seeds. H4 could not be tested.")
verdict = {"supported": "✔ supported", "not supported": "✘ not supported", "partly supported": "~ partly"}
rows = [["H1", "SAC > PPO at 300k and 1M; biggest gap HalfCheetah",
         "SAC ahead on all 3 envs; gap +488% on HalfCheetah (only HC significant)", "✔ supported"],
        ["H2", "PPO ≥ 4× cheaper per step", "SAC 14.5× slower per step; PPO higher return per CPU-hour on all envs",
         "✔ supported"],
        ["H3", "PPO more stable across seeds", "Opposite: PPO CV 0.34 / 0.55 vs SAC 0.17 / 0.01 (Hopper / Walker2d)",
         "✘ not supported"],
        ["H4", "auto α ≥ fixed α = 0.2", "Not run (compute budget)", "– not tested"]]
table(s, pd.DataFrame(rows, columns=["", "Prediction (Part 1)", "Evidence", "Verdict"]),
      Inches(0.4), Inches(1.4), Inches(12.5), Inches(3.6), size=16, highlight_col=3)
_text(s, Inches(0.5), Inches(5.4), Inches(9.0), Inches(1.4), [
    "Surprise: SAC is noisier within a run (more large drops on Hopper) but more consistent across seeds"],
    size=18, bold=True)

# ----------------------------------------------------------------------------------------------- 12 stability
s = slide("Stability across seeds", "5 · Results",
          "(~50 s) This figure shows every individual seed. You can see why H3 failed. PPO on Walker2d ranges from "
          "about 750 to 5,000 depending on the seed, and on Hopper two seeds plateau around 1,600. SAC's seeds stay "
          "together, although the Hopper curves have sharp temporary drops, which is the instability I expected for "
          "Q-learning when episodes end in falls. The practical lesson is that a single PPO run can be very "
          "misleading on these tasks.")
pic(s, "per_seed_curves.png", Inches(0.3), Inches(1.3), w=Inches(12.7))

# ----------------------------------------------------------------------------------------------- 13 demo
s = slide("Demo: what the agents learned", "6 · Demonstration",
          "(~120 s, play the video) The demo has three parts. First, PPO and SAC side by side after one million "
          "steps on each task, with the return shown live. On HalfCheetah, look at PPO: it flips onto its back and "
          "runs upside down. That is a well-known local optimum: it earns some forward reward, so PPO never escapes "
          "it, which explains the plateau around 1,800. SAC runs upright with a fast bounding gait and reaches about "
          "4,800 in these 450 steps. On Hopper both hop forward; on Walker2d SAC walks with a "
          "steadier gait. Second, the SAC HalfCheetah policy at 100k, 300k and one million steps, showing how the "
          "gait develops. Third, a failure case: PPO seed 5 on Walker2d, which never learned a stable gait, next to "
          "seed 1, which did. This is the across-seed variance from the results, made visible.")
reel = os.path.join(VID, "demo_reel.mp4")
poster = os.path.join(VID, "demo_poster.png")
if os.path.exists(reel):
    if not os.path.exists(poster):
        import imageio.v2 as imageio
        r = imageio.get_reader(reel)
        imageio.imwrite(poster, r.get_data(int(4 * r.get_meta_data()["fps"])))
        r.close()
    s.shapes.add_movie(reel, Inches(0.5), Inches(1.4), Inches(12.3), Inches(4.1), poster_frame_image=poster,
                       mime_type="video/mp4")
_text(s, Inches(0.6), Inches(5.75), Inches(9.0), Inches(1.2), [
    "1 · PPO vs SAC after 1M steps (each env): PPO's HalfCheetah runs upside down, a local optimum",
    "2 · SAC at 100k / 300k / 1M   3 · failure: PPO Walker2d seed 5",
    "File: videos/demo_reel.mp4 (rendered from the saved checkpoints by scripts/record_demo.py)"], size=16)

# ----------------------------------------------------------------------------------------------- 14 challenges
s = slide("Challenges and limitations", "5 · Results",
          "(~60 s) The main challenges were practical. SAC is expensive: about 10 CPU hours per million steps, so "
          "the project depended on free GPU time, and managing time-limited sessions took real engineering. The "
          "main limitation is statistical: with 2 to 3 SAC seeds, only the HalfCheetah difference is significant, "
          "and Hopper and Walker2d conclusions are indicative. The ablation is missing. Hyperparameters are the "
          "standard published ones and were not tuned per task, which is fair to both but may not be optimal. And "
          "everything is in simulation.")
box(s, Inches(0.5), Inches(1.4), Inches(6.0), Inches(4.4), "Challenges", [
    "SAC cost: ~10 CPU-h per 1M steps → depended on free GPU quota",
    "12 h session limits → built stop/resume and a job queue",
    "Lost GPU session (state not carried over)",
    "Library issues: ClipAction bug, rliable incompatibility"], color=NAVY, size=17)
box(s, Inches(6.8), Inches(1.4), Inches(6.0), Inches(4.4), "Limitations", [
    "2-3 SAC seeds: only the HalfCheetah gap is significant",
    "Entropy ablation (H4) not run",
    "Standard hyperparameters, not tuned per task",
    "Simulation only: no sim-to-real transfer"], color=RED, size=17)

# ----------------------------------------------------------------------------------------------- 15 ethics
s = slide("Ethical and practical considerations", "7 · Ethics",
          "(~70 s) Although this is a simulation benchmark, it raises real considerations. Safety: these policies "
          "exploit the simulator, and SAC's gaits are aggressive; transferred to a real robot without constraints "
          "they could damage hardware or hurt people, so deployment needs safety constraints and testing. "
          "Reliability: one PPO seed failed completely. A single training run can give a misleading picture, so "
          "claims and deployments should rest on several seeds with uncertainty reported. Accountability and "
          "reproducibility: all code, configs, logs and checkpoints are public. Compute and environment: SAC used "
          "about 14 times more compute per step, which is a real energy and access cost; cheaper methods can be the "
          "responsible choice. And AI use: I used Claude as an assistant, disclosed in the repository and the last "
          "slide; I reviewed and verified all results myself.")
_bullets(s, Inches(0.6), Inches(1.4), Inches(12.2), Inches(5.6), [
    "Safety: simulator-optimized gaits are aggressive; real robots need constraints, limits and testing",
    "Reliability: one PPO seed never learned to walk; one run can mislead → report several seeds + uncertainty",
    "Reproducibility and accountability: code, configs, logs and checkpoints are public",
    "Compute and energy: SAC costs 14.5× more per step; access to compute shapes who can do RL research",
    "AI assistance: Claude used as a coding and writing assistant; disclosed; results checked by me",
], size=20)

# ----------------------------------------------------------------------------------------------- 16 conclusion
s = slide("Conclusion and future work", "8 · Conclusion",
          "(~70 s) To conclude. SAC learns much better policies per environment step, most of all on HalfCheetah, "
          "where it is almost six times better. PPO is far cheaper, 14.5 times per step on the same CPU, and wins "
          "per CPU-hour. Contrary to my hypothesis, SAC was more consistent across seeds than PPO. So the practical "
          "rule is: with a GPU or a sample budget, use SAC; on a CPU-only budget, PPO is the efficient choice, but "
          "run several seeds. Future work: complete 5 seeds and the entropy ablation, tune hyperparameters per task, "
          "test parallel environments for PPO, and look at robustness and sim-to-real transfer. "
          "AI disclosure: I used Claude, an AI assistant by Anthropic, for help with code, running experiments on "
          "Kaggle, and drafting these slides; I checked the code, results and text. Thank you.")
box(s, Inches(0.5), Inches(1.4), Inches(6.1), Inches(4.1), "Key findings", [
    "SAC: far higher return per step (≈ 6× on HalfCheetah)",
    "PPO: 14.5× cheaper per step; better return per CPU-hour",
    "SAC more consistent across seeds (H3 reversed)",
    "Rule: GPU / sample budget → SAC; CPU budget → PPO with several seeds"], color=RED, size=17)
box(s, Inches(6.8), Inches(1.4), Inches(6.0), Inches(4.1), "Future work", [
    "5 seeds for SAC + the α ablation (H4)",
    "Per-task hyperparameter tuning",
    "Parallel environments for PPO; wall-clock-matched comparison",
    "Robustness tests and sim-to-real"], color=BLUE, size=17)
_text(s, Inches(0.5), Inches(5.75), Inches(9.0), Inches(1.2), [
    "AI disclosure: Claude (Anthropic) assisted with code, running the Kaggle experiments and drafting slides; "
    "I reviewed and verified all code, results and text.",
    "Code and results: github.com/AnisBak/ppo-vs-sac"], size=14, color=GREY)

assert _n[0] == TOTAL, _n[0]
prs.save(OUT)
print("saved", OUT)
