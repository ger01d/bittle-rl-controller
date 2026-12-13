"""Early stop of collapsed runs (train.should_stop + the train() wiring, with a mocked PPO)."""
import json
import os
import pickle
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from bittle_rl_controller import config, train  # noqa: E402


def test_should_stop_rule():
    rise = [-60.9, -22.9, -9.7, -2.6, 1.5, 2.9, 4.5, 4.9, 6.2, 6.2, 6.4, 5.9]
    assert not any(train.should_stop(rise[:i], 10.0, 3.0) for i in range(1, len(rise) + 1))
    assert train.should_stop([1.0, 6.9, 7.2, -40.9], 10.0, 3.0)              # rear20_fwd_s0 @41M
    assert not train.should_stop([-60.0, -20.0, -40.0], 10.0, 3.0)            # before min_best
    assert not train.should_stop([5.0], 10.0, 3.0)
    assert train.should_stop([15.8, 5.0], 10.0, 3.0)


def _fake_ppo(rewards):
    """Stand-in for brax ppo train: per eval, save params then report (brax's order)."""
    def fake_train(environment, network_factory, progress_fn, policy_params_fn, num_timesteps, num_evals, **_):
        step = 0
        for i, r in enumerate(rewards):
            step = (i + 1) * 1000
            policy_params_fn(step, None, {"step": step})
            progress_fn(step, {"eval/episode_reward": r})
        return None, {"step": step}, None
    return fake_train


@pytest.mark.parametrize("rewards,stopped", [([2.0, 6.0, 7.2, -40.9, 8.0], True), ([2.0, 6.0, 7.2, 7.5], False)])
def test_train_early_stop_wiring(tmp_path, monkeypatch, rewards, stopped):
    from brax.training.agents.ppo import train as ppo_lib
    from brax.io import model as brax_model

    monkeypatch.setattr(ppo_lib, "train", _fake_ppo(rewards))
    monkeypatch.setattr(brax_model, "save_params", lambda path, p: pickle.dump(p, open(path, "wb")))
    monkeypatch.setattr(brax_model, "load_params", lambda path: pickle.load(open(path, "rb")))
    cfg = config.build(os.path.join(ROOT, "configs", "examples", "smoke.yaml"))
    run = tmp_path / "run"
    params = train.train(cfg, str(run))
    final = pickle.load(open(run / "params.pkl", "rb"))
    if stopped:
        info = json.load(open(run / "early_stop.json"))
        assert info["stopped_at"] == 4000 and info["best_step"] == 3000
        assert final == {"step": 3000} == params
        assert not (run / "params_5000.pkl").exists()       # training really ended
        assert json.load(open(run / "timing.json"))["steps"] == 4000
    else:
        assert not (run / "early_stop.json").exists()
        assert final == {"step": 4000}
