"""The env reproduces the development environment the pretrained policy was trained in.

tests/data/baseline_trace.npz was recorded with the original (unpruned) development code: the
pretrained policy and random actions under brax's training wrappers (auto-reset at 250 steps), and
a forward / curve / backward command schedule, 400 steps each. Observations must match exactly;
rewards to float rounding (the pruned reward sum rounds 1 ulp differently in a few steps)."""
import json
import os

import numpy as np
import pytest

from trace_util import SCHEDULE, traces

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "pretrained", "bittle_walk")


@pytest.fixture(scope="module")
def trace():
    from brax.io import model as brax_model

    from bittle_rl_controller.env import make_env
    from bittle_rl_controller.train import make_network_factory

    cfg = json.load(open(os.path.join(RUN, "config.json")))
    xml = os.path.join(RUN, "snapshot", "bittle.xml")
    er = make_env(cfg, xml_path=xml)
    es = make_env(cfg, xml_path=xml, cmd_schedule=SCHEDULE)
    return traces(er, es, make_network_factory(cfg["network"]), brax_model.load_params(os.path.join(RUN, "params.pkl")))


@pytest.mark.parametrize("case", ["policy", "random", "sched"])
def test_matches_development_env(trace, case):
    ref = np.load(os.path.join(ROOT, "tests", "data", "baseline_trace.npz"))
    for part in ("obs0", "priv0", "obs", "priv", "done"):
        np.testing.assert_array_equal(trace[f"{case}_{part}"], ref[f"{case}_{part}"], err_msg=f"{case}_{part}")
    np.testing.assert_allclose(trace[f"{case}_reward"], ref[f"{case}_reward"], rtol=0, atol=1e-6)
