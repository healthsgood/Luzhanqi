"""Unit tests for M2 CTDE components (zero-cheating isolation, God Critic, CF baseline)."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx.utils import tree_flatten  # noqa: E402

from douloop import _core  # noqa: E402
from douloop.mlx_critic import GodCriticConfig, MlxGodCritic, MlxGodValueCritic, compute_cf_advantage_np  # noqa: E402
from douloop.mlx_model import MlxDouLoopNet  # noqa: E402
from douloop.model import DouLoopConfig  # noqa: E402
from nano_ml.mlx_fused_kernels import _metal_ok  # noqa: E402


def test_actor_blind_vs_god_privileged_dims() -> None:
    e = _core.GameEngine(seed=2026, seat_rot=0)
    s_v, h_v, a_v, r_v = e.encode_douloop(64)
    g_v = e.encode_god()
    assert len(s_v) == _core.DL_STATIC_FEATS == 182
    assert len(g_v) == _core.DL_GOD_STATIC_DIM == 112
    assert np.all(np.isfinite(s_v))
    assert np.all(np.isfinite(g_v))
    # God state sees exact own + next + prev hands (sum of card counts == 54 - played == 54 at start)
    g_arr = np.asarray(g_v)
    total_cards = g_arr[:45].sum() * 8.0
    assert abs(total_cards - 54.0) < 1e-4


def test_counterfactual_advantage_zero_mean_under_cand_policy() -> None:
    rng = np.random.default_rng(7)
    bsz, m = 12, 20
    q = rng.normal(size=(bsz, m)).astype(np.float32)
    av = np.zeros((bsz, m), dtype=bool)
    pi = np.zeros((bsz, m), dtype=np.float32)
    is_pass = np.zeros((bsz, m), dtype=bool)
    taken = np.zeros(bsz, dtype=np.int32)
    for b in range(bsz):
        cnt = int(rng.integers(3, m + 1))
        av[b, :cnt] = True
        raw = rng.uniform(0.1, 1.0, size=cnt)
        pi[b, :cnt] = raw / raw.sum()
        is_pass[b, 0] = True
        taken[b] = int(rng.integers(0, cnt))

    # Full candidate set (top_k = m) -> E_pi[A_cf] must equal 0 exactly!
    adv_sum = np.zeros(bsz, dtype=np.float32)
    for a in range(m):
        idx = np.full(bsz, a, dtype=np.int32)
        adv_a, base_a = compute_cf_advantage_np(q, pi, av, idx, is_pass, top_k=m)
        adv_sum += np.where(av[:, a], pi[:, a] * adv_a, 0.0)
        assert np.all(np.isfinite(base_a))
    assert np.max(np.abs(adv_sum)) < 1e-5

    # Small top_k=4 still includes PASS anchor + taken action and stays finite.
    adv_k, base_k = compute_cf_advantage_np(q, pi, av, taken, is_pass, top_k=4)
    assert np.all(np.isfinite(adv_k)) and np.all(np.isfinite(base_k))


@pytest.mark.skipif(not _metal_ok(), reason="Metal GPU required")
@pytest.mark.parametrize("h_len,m_len", [(24, 16), (64, 96)])
def test_god_critic_fwd_bwd_and_actor_isolation(h_len: int, m_len: int) -> None:
    mx.random.seed(99)
    cfg = GodCriticConfig(
        god_static_dim=_core.DL_GOD_STATIC_DIM,
        hist_dim=_core.DL_HIST_DIM,
        act_dim=_core.DL_ACT_DIM,
        rule_dim=_core.DL_RULE_DIM,
        max_hist=64,
        d_model=48,
        num_heads=4,
        actor_embed_dim=32,
    )
    critic = MlxGodCritic(cfg, use_fused_msl=True)
    bsz = 6
    g = mx.random.normal((bsz, 112))
    h = mx.random.normal((bsz, h_len, 24))
    a = mx.random.normal((bsz, m_len, 32))
    r = mx.random.normal((bsz, 12))
    hv = mx.ones((bsz, h_len), dtype=mx.bool_)
    av = mx.arange(m_len)[None, :] < mx.array([max(1, (i * 5) % m_len + 1) for i in range(bsz)])[:, None]

    def loss_fn(m):
        qw, qe, emb = m(g, h, a, r, hv, av)
        return mx.mean(mx.where(av, qw**2 + qe**2, 0.0)) + mx.mean(emb**2)

    q_wp, q_ev, emb = critic(g, h, a, r, hv, av)
    val, grads = nn.value_and_grad(critic, loss_fn)(critic)
    mx.eval(q_wp, q_ev, emb, val, grads)
    assert q_wp.shape == (bsz, m_len)
    assert q_ev.shape == (bsz, m_len)
    assert emb.shape == (bsz, 32)
    assert bool(mx.all(mx.isfinite(q_wp)).item())
    assert bool(mx.all(mx.isfinite(q_ev)).item())
    for _, gv in tree_flatten(grads):
        assert bool(mx.all(mx.isfinite(gv)).item())

    # Actor parameter tree must NEVER contain any god/critic/align parameters.
    actor = MlxDouLoopNet(DouLoopConfig(d_model=32, num_heads=4, default_loops=3))
    for k, _ in tree_flatten(actor.parameters()):
        assert "god" not in k and "critic" not in k and "align" not in k


@pytest.mark.skipif(not _metal_ok(), reason="Metal GPU required")
def test_v_god_value_critic_fwd_bwd() -> None:
    mx.random.seed(11)
    vc = MlxGodValueCritic(GodCriticConfig(d_model=64, num_heads=4), use_fused_msl=True)
    g = mx.random.normal((8, 112))
    h = mx.random.normal((8, 24, 24))
    r = mx.random.normal((8, 12))
    hv = mx.ones((8, 24), dtype=mx.bool_)

    def loss_fn(m):
        vw, ve = m(g, h, r, hv)
        return mx.mean(vw**2 + ve**2)

    vw, ve = vc(g, h, r, hv)
    val, grads = nn.value_and_grad(vc, loss_fn)(vc)
    mx.eval(vw, ve, val, grads)
    assert vw.shape == (8,) and ve.shape == (8,)
    assert bool(mx.all(mx.isfinite(vw)).item()) and bool(mx.all(mx.isfinite(ve)).item())
    for _, gv in tree_flatten(grads):
        assert bool(mx.all(mx.isfinite(gv)).item())
