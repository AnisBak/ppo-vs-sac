"""
Render the demo reel from saved checkpoints (CPU, a few minutes):

    python -m scripts.record_demo            # -> videos/demo_reel.mp4 (+ one mp4 per segment)

Segments
  1. PPO vs SAC side by side after 1M steps, one per environment (seed 1, deterministic policy)
  2. SAC on HalfCheetah after 100k / 300k / 1M steps (how the behaviour develops)
  3. A failure case: the PPO Walker2d seed that never learned to walk (seed 5)
"""
import argparse
import os

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ppo.networks import ActorCritic
from sac.networks import Actor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "videos")
FPS = 30
W = H = 400


def font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_policy(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    if ck["algo"] == "ppo":
        model = ActorCritic(ck["obs_dim"], ck["act_dim"], ck["config"]["hidden_size"])
        model.load_state_dict(ck["model"])
        mean, var = np.asarray(ck["obs_rms"]["mean"]), np.asarray(ck["obs_rms"]["var"])
        clip = ck["config"].get("obs_clip", 10.0)

        def act(obs):
            o = np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip, clip).astype(np.float32)
            return model.act_deterministic(torch.as_tensor(o)[None])[0].numpy()
        return act, True                     # PPO actions are clipped to the action box
    actor = Actor(ck["obs_dim"], ck["act_dim"], ck["config"]["hidden_size"])
    actor.load_state_dict(ck["actor"])
    return (lambda obs: actor.act_deterministic(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()), False


def rollout(env_id, ckpt, steps, seed=10000):
    """Frames and the running episode return for one deterministic episode."""
    act, clip = load_policy(ckpt)
    env = gym.make(env_id, render_mode="rgb_array", width=W, height=H, camera_name="track")   # follows the robot
    obs, _ = env.reset(seed=seed)
    frames, rets, ret = [], [], 0.0
    for _ in range(steps):
        a = act(obs)
        if clip:
            a = np.clip(a, env.action_space.low, env.action_space.high)
        obs, r, term, trunc, _ = env.step(a)
        ret += r
        frames.append(env.render())
        rets.append(ret)
        if term or trunc:
            break
    env.close()
    return frames, rets


def label(frame, title, ret, fallen=False):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 34], fill=(0, 0, 0))
    d.text((8, 5), title, fill=(255, 255, 255), font=font(20))
    d.text((8, H - 30), f"return {ret:,.0f}" + ("   (episode ended: fell)" if fallen else ""),
           fill=(255, 255, 0), font=font(18))
    return np.asarray(img)


def side_by_side(panels, steps):
    """panels: list of (title, env_id, ckpt). Shorter episodes freeze on their last frame."""
    runs = [(t, rollout(e, c, steps)) for t, e, c in panels]
    n = max(len(f) for _, (f, _) in runs)
    out = []
    for i in range(n):
        tiles = []
        for t, (f, r) in runs:
            j = min(i, len(f) - 1)
            tiles.append(label(f[j], t, r[j], fallen=i >= len(f) and len(f) < steps))
        out.append(np.concatenate(tiles, axis=1))
    return out


def title_card(text, sub, width, seconds=2.5):
    img = Image.new("RGB", (width, H), (20, 24, 32))
    d = ImageDraw.Draw(img)
    d.text((30, H // 2 - 50), text, fill=(255, 255, 255), font=font(34))
    d.text((30, H // 2 + 10), sub, fill=(190, 190, 190), font=font(22))
    return [np.asarray(img)] * int(seconds * FPS)


def pad(frames, width):
    if frames[0].shape[1] == width:
        return frames
    out = []
    for f in frames:
        canvas = np.full((H, width, 3), 20, np.uint8)
        x = (width - f.shape[1]) // 2
        canvas[:, x:x + f.shape[1]] = f
        out.append(canvas)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=450, help="env steps per clip (~15 s at 30 fps)")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    width = 3 * W
    reel = []
    segments = []
    for env in ("HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"):
        segments.append((f"1_ppo_vs_sac_{env}", f"{env}: PPO vs SAC after 1M steps", "seed 1, deterministic policy",
                         side_by_side([("PPO", env, f"{RES}/ppo/{env}_seed1/final.pt"),
                                       ("SAC", env, f"{RES}/sac/{env}_seed1/final.pt")], a.steps)))
    segments.append(("2_sac_progress_HalfCheetah", "SAC on HalfCheetah during training", "100k, 300k and 1M steps",
                     side_by_side([(f"SAC @ {k}", "HalfCheetah-v5", f"{RES}/sac/HalfCheetah-v5_seed1/ckpt_{k}.pt")
                                   for k in ("100k", "300k", "1M")], a.steps)))
    segments.append(("3_failure_ppo_Walker2d_seed5", "Failure case: PPO Walker2d, seed 5",
                     "final return 745: it never learned a stable gait",
                     side_by_side([("PPO seed 5 (failed)", "Walker2d-v5", f"{RES}/ppo/Walker2d-v5_seed5/final.pt"),
                                   ("PPO seed 1 (worked)", "Walker2d-v5", f"{RES}/ppo/Walker2d-v5_seed1/final.pt")],
                                  a.steps)))
    for name, title, sub, frames in segments:
        imageio.mimsave(os.path.join(OUT, name + ".mp4"), frames, fps=FPS, macro_block_size=8)
        reel += title_card(title, sub, width) + pad(frames, width)
        print("wrote", name, len(frames), "frames", flush=True)
    imageio.mimsave(os.path.join(OUT, "demo_reel.mp4"), reel, fps=FPS, macro_block_size=8)
    print("wrote", os.path.join(OUT, "demo_reel.mp4"), f"{len(reel) / FPS:.0f} s")


if __name__ == "__main__":
    main()
