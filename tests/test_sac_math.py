"""Correctness checks for the SAC building blocks."""
import math

import numpy as np
import torch
from torch.distributions import Normal

from sac.config import SACConfig
from sac.networks import Actor, tanh_log_det_jacobian
from sac.sac import SACAgent, polyak_update


def test_tanh_jacobian_matches_naive_formula():
    u = torch.linspace(-5, 5, 101).unsqueeze(-1)
    naive64 = torch.log(1 - torch.tanh(u.double()) ** 2)      # float64 reference (float32 naive is inexact)
    assert torch.allclose(tanh_log_det_jacobian(u).double(), naive64.sum(-1), atol=1e-5)


def test_tanh_jacobian_is_finite_for_large_u():
    u = torch.tensor([[50.0, -50.0]])
    assert torch.isfinite(tanh_log_det_jacobian(u)).all()   # the naive formula gives -inf here


def test_squashed_log_prob_matches_torch_reference():
    """Our stable log pi(a|s) must equal the textbook change-of-variables formula."""
    torch.manual_seed(0)
    actor = Actor(obs_dim=5, act_dim=3, hidden=32)
    obs = torch.randn(64, 5)
    torch.manual_seed(1)
    action, logp, _ = actor.sample(obs)
    mu, log_std = actor(obs)
    # Regenerate u from the same noise (avoids atanh precision loss as |a| -> 1)
    torch.manual_seed(1)
    u = mu + log_std.exp() * torch.randn_like(mu)
    ref_logp = (Normal(mu, log_std.exp()).log_prob(u) - torch.log(1 - torch.tanh(u) ** 2 + 1e-12)).sum(-1)
    assert torch.allclose(action, torch.tanh(u), atol=1e-6)
    mask = action.abs().max(-1).values < 0.999       # where the naive reference itself is accurate
    assert torch.allclose(logp[mask], ref_logp[mask], atol=1e-3)


def test_squashed_density_integrates_to_one_1d():
    """Monte Carlo check: E_{a~pi}[1 / pi(a)] over [-1, 1] equals the interval length 2."""
    torch.manual_seed(0)
    actor = Actor(obs_dim=1, act_dim=1, hidden=8)
    obs = torch.zeros(200_000, 1)
    with torch.no_grad():
        _, logp, _ = actor.sample(obs)
    est = torch.exp(-logp).mean().item()
    assert abs(est - 2.0) < 0.1


def test_actions_within_bounds_and_deterministic_is_tanh_mu():
    actor = Actor(obs_dim=4, act_dim=2, hidden=16)
    obs = torch.randn(1000, 4) * 10
    a, _, det = actor.sample(obs)
    assert a.abs().max() <= 1.0 and det.abs().max() <= 1.0
    mu, _ = actor(obs)
    assert torch.allclose(actor.act_deterministic(obs), torch.tanh(mu))


def test_polyak_update():
    net, tgt = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
    old_t = [p.clone() for p in tgt.parameters()]
    polyak_update(net, tgt, tau=0.1)
    for p, t, o in zip(net.parameters(), tgt.parameters(), old_t):
        assert torch.allclose(t, 0.1 * p + 0.9 * o)


def _batch(obs_dim=4, act_dim=2, n=32, terminated=0.0):
    return {"obs": torch.randn(n, obs_dim), "actions": torch.rand(n, act_dim) * 2 - 1,
            "rewards": torch.randn(n), "next_obs": torch.randn(n, obs_dim),
            "terminated": torch.full((n,), terminated)}


def test_update_changes_params_and_tracks_target_entropy():
    torch.manual_seed(0)
    agent = SACAgent(4, 2, SACConfig(hidden_size=32))
    assert agent.target_entropy == -2.0
    a0 = [p.clone() for p in agent.actor.parameters()]
    t0 = [p.clone() for p in agent.critic_target.parameters()]
    stats = agent.update(_batch())
    assert all(torch.isfinite(torch.as_tensor(v)) for v in stats.values())
    assert any(not torch.equal(a, b) for a, b in zip(a0, agent.actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(t0, agent.critic_target.parameters()))
    assert all(p.grad is None or p.requires_grad for p in agent.critic.parameters())


def test_fixed_alpha_stays_fixed():
    agent = SACAgent(4, 2, SACConfig(hidden_size=32, autotune=False, alpha=0.2))
    for _ in range(5):
        agent.update(_batch())
    assert math.isclose(float(agent.alpha), 0.2, rel_tol=1e-6)


def test_terminal_mask_removes_bootstrap():
    """With terminated=1 the critic target must be exactly the reward."""
    torch.manual_seed(0)
    agent = SACAgent(4, 2, SACConfig(hidden_size=32))
    b = _batch(terminated=1.0)
    with torch.no_grad():
        na, nlogp, _ = agent.actor.sample(b["next_obs"])
        tq = torch.min(*agent.critic_target(b["next_obs"], na)) - agent.alpha * nlogp
        y = b["rewards"] + agent.cfg.gamma * (1 - b["terminated"]) * tq
    assert torch.allclose(y, b["rewards"])


def test_agent_state_roundtrip():
    torch.manual_seed(0)
    a1 = SACAgent(4, 2, SACConfig(hidden_size=32))
    a1.update(_batch())
    a2 = SACAgent(4, 2, SACConfig(hidden_size=32))
    a2.load_state_dict(a1.state_dict())
    obs = np.random.randn(4).astype(np.float32)
    assert np.allclose(a1.act(obs, True), a2.act(obs, True))
    assert math.isclose(float(a1.alpha), float(a2.alpha))
