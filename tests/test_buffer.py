"""Tests for the padded-slot replay buffer."""

import numpy as np

from fluid_rl.algos.buffers import ReplayBuffer


def _batch(b: int, m: int, d: int):
    return (
        np.random.randn(b, m, d).astype("float32"),
        np.ones((b, m), "float32"),
        np.zeros((b, m), "int64"),
        np.zeros((b, m), "float32"),
        np.random.randn(b, m, d).astype("float32"),
        np.ones((b, m), "float32"),
        np.zeros((b,), "float32"),
    )


def test_add_sample_and_wrap():
    m, d = 4, 11
    buf = ReplayBuffer(capacity=100, max_agents=m, obs_dim=d, seed=0)

    obs, mask, act, rew, nobs, nmask, done = _batch(8, m, d)
    buf.add_batch(obs, mask, act, rew, nobs, nmask, done)
    assert len(buf) == 8

    # Push past capacity in uneven batches to exercise wrap + split copy.
    for _ in range(20):
        obs, mask, act, rew, nobs, nmask, done = _batch(7, m, d)
        buf.add_batch(obs, mask, act, rew, nobs, nmask, done)
    assert len(buf) == 100

    batch = buf.sample(32)
    assert batch.obs.shape == (32, m, d)
    assert batch.actions.shape == (32, m)
    assert batch.done.shape == (32,)
    assert batch.obs.device.type == "cpu"
