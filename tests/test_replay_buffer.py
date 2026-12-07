import numpy as np

from sac.replay_buffer import ReplayBuffer


def _fill(buf, n, start=0):
    for i in range(start, start + n):
        buf.add(np.full(3, i), np.full(2, i), float(i), np.full(3, i + 1), i % 7 == 0)


def test_wraparound_keeps_latest():
    buf = ReplayBuffer(10, 3, 2)
    _fill(buf, 25)
    assert len(buf) == 10 and buf.ptr == 5
    assert sorted(buf.rewards.tolist()) == list(map(float, range(15, 25)))


def test_sample_shapes_and_consistency():
    buf = ReplayBuffer(100, 3, 2, seed=0)
    _fill(buf, 50)
    b = buf.sample(256)
    assert b["obs"].shape == (256, 3) and b["actions"].shape == (256, 2)
    assert b["rewards"].shape == (256,) and b["terminated"].shape == (256,)
    # each sampled row must be one coherent transition
    assert np.allclose(b["obs"][:, 0].numpy(), b["rewards"].numpy())
    assert np.allclose(b["next_obs"][:, 0].numpy(), b["rewards"].numpy() + 1)
    assert b["rewards"].max() < 50


def test_save_load_roundtrip(tmp_path):
    buf = ReplayBuffer(20, 3, 2, seed=1)
    _fill(buf, 30)
    buf.sample(8)
    path = tmp_path / "buf.npz"
    buf.save(str(path))
    buf2 = ReplayBuffer(20, 3, 2, seed=99)
    buf2.load(str(path))
    assert buf2.ptr == buf.ptr and len(buf2) == len(buf)
    assert np.array_equal(buf2.obs, buf.obs) and np.array_equal(buf2.terminated, buf.terminated)
    # restored RNG -> identical future samples
    assert np.array_equal(buf.sample(16)["rewards"].numpy(), buf2.sample(16)["rewards"].numpy())
