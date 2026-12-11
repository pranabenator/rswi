"""Validation test suite for rswi_interactive_laboratory_v2_0.py."""

from __future__ import annotations

import importlib.util
import math
import py_compile
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_PATH = Path(__file__).resolve().parent / "rswi_interactive_laboratory_v2_0.py"

class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def slider(self, *args, value=0.5, **kwargs):
        return value

    def number_input(self, *args, value=1.0, **kwargs):
        return value

    def select_slider(self, *args, value=1000, **kwargs):
        return value

    def __getattr__(self, name: str):
        def _noop(*args, **kwargs):
            return _DummyCtx()

        return _noop


class _DummyStreamlit(types.ModuleType):
    """Minimal stub so importing the Streamlit script runs without a browser."""

    def __init__(self):
        super().__init__("streamlit")
        self.session_state: dict = {}
        self.sidebar = _DummyCtx()

    def cache_data(self, *args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorator(fn):
            return fn

        return decorator

    def number_input(self, label, min_value=None, max_value=None, value=0.0, step=None, **kwargs):
        return value if value is not None else (min_value if min_value is not None else 0.0)

    def slider(self, label, min_value=None, max_value=None, value=0.0, step=None, **kwargs):
        return value if value is not None else (min_value if min_value is not None else 0.0)

    def select_slider(self, label, options=None, value=None, **kwargs):
        if value is not None:
            return value
        return options[0] if options else 0

    def tabs(self, tab_names):
        return [_DummyCtx() for _ in tab_names]

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_DummyCtx() for _ in range(count)]

    def button(self, *args, **kwargs):
        return False

    def download_button(self, *args, **kwargs):
        return False

    def __getattr__(self, name: str):
        def _noop(*args, **kwargs):
            return _DummyCtx()

        return _noop


@pytest.fixture(scope="module")
def app_mod():
    assert APP_PATH.exists(), f"Missing target script: {APP_PATH}"
    py_compile.compile(str(APP_PATH), doraise=True)

    stub_st = _DummyStreamlit()
    prev_st = sys.modules.get("streamlit")
    sys.modules["streamlit"] = stub_st
    try:
        spec = importlib.util.spec_from_file_location("rswi_v2_0", str(APP_PATH))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev_st is not None:
            sys.modules["streamlit"] = prev_st
        else:
            sys.modules.pop("streamlit", None)


def test_compiles_cleanly():
    assert APP_PATH.exists()
    py_compile.compile(str(APP_PATH), doraise=True)


def test_runway_zero_and_positive_shortfall(app_mod):
    alloc = np.array([2.0, 0.4, 0.0])
    wealth = np.array([10.0, 6.0, 5.0])
    price = np.array([2.0, 2.0, 2.5])
    need = 1.0

    shortfall, tau = app_mod.runway(alloc, wealth, price, need)
    np.testing.assert_allclose(shortfall, np.array([0.0, 0.6, 1.0]))
    assert math.isinf(tau[0]) and tau[0] > 0
    np.testing.assert_allclose(tau[1], 6.0 / (2.0 * 0.6))
    np.testing.assert_allclose(tau[2], 5.0 / (2.5 * 1.0))


def test_status_label_and_color(app_mod):
    target = 12.0
    assert "GREEN" in app_mod.status_label(math.inf, target)
    assert "GREEN" in app_mod.status_label(12.0, target)
    assert "YELLOW" in app_mod.status_label(5.0, target)
    assert "RED" in app_mod.status_label(0.0, target)

    assert app_mod.status_color(12.0, target) == app_mod.GREEN
    assert app_mod.status_color(5.0, target) == app_mod.YELLOW
    assert app_mod.status_color(0.0, target) == app_mod.RED


def test_exact_rswi_midpoint_and_validation(app_mod):
    with pytest.raises(ValueError):
        app_mod.exact_rswi_midpoint(
            p=0.01, n_households=100, need=1.0, horizon=12.0,
            sigma_low=1.2, sigma_high=0.8, b_logmean=0.0, b_logsd=0.15,
            wealth_median=3.0, wealth_logsd=0.35,
        )

    low_p = app_mod.exact_rswi_midpoint(
        p=0.005, n_households=100, need=1.0, horizon=12.0,
        sigma_low=0.55, sigma_high=1.15, b_logmean=0.0, b_logsd=0.15,
        wealth_median=3.0, wealth_logsd=0.35, nodes=1000,
    )
    high_p = app_mod.exact_rswi_midpoint(
        p=0.020, n_households=100, need=1.0, horizon=12.0,
        sigma_low=0.55, sigma_high=1.15, b_logmean=0.0, b_logsd=0.15,
        wealth_median=3.0, wealth_logsd=0.35, nodes=1000,
    )
    assert 0.0 <= low_p <= 1.0
    assert 0.0 <= high_p <= 1.0
    assert high_p >= low_p


def test_exp1_simulation_reproducibility_and_quadrature_match(app_mod):
    pgrid = np.array([0.005, 0.010, 0.020])
    s1, d1 = app_mod.exp1_simulation(
        draws=5000, seed=20261112, n_households=100, need=1.0, horizon=12.0,
        sigma_low=0.55, sigma_high=1.15, b_logmean=0.0, b_logsd=0.15,
        wealth_median=3.0, wealth_logsd=0.35, p_values=pgrid,
    )
    s2, _ = app_mod.exp1_simulation(
        draws=5000, seed=20261112, n_households=100, need=1.0, horizon=12.0,
        sigma_low=0.55, sigma_high=1.15, b_logmean=0.0, b_logsd=0.15,
        wealth_median=3.0, wealth_logsd=0.35, p_values=pgrid,
    )
    assert len(s1) == 3
    assert len(d1) == 5000
    np.testing.assert_allclose(s1["RSWI Monte Carlo"], s2["RSWI Monte Carlo"])
    max_diff = float(np.max(np.abs(s1["RSWI Monte Carlo"] - s1["RSWI quadrature"])))
    assert max_diff < 0.05


def test_allocation_rules_and_supply_exhaustion(app_mod):
    shares = np.array([0.5, 0.3, 0.2])
    wealth = np.array([1.0, 5.0, 12.0])
    need = 1.0
    supply = 1.8

    r2 = app_mod.capped_proportional(shares, supply, need)
    assert np.all(r2 <= need + 1e-12)
    np.testing.assert_allclose(r2.sum(), supply)

    r5, tdag = app_mod.maximin_rule(wealth, b=1.0, supply=supply, need=need)
    assert tdag > 0
    np.testing.assert_allclose(r5.sum(), supply)

    xhc, count = app_mod.headcount_rule(wealth, b=1.0, supply=supply, need=need, target=12.0)
    assert 0 <= count <= len(shares)
    assert xhc.sum() <= supply + 1e-12

    rules, tdag_all = app_mod.rule_allocations(
        shares, wealth, b=1.0, sigma=0.6, n_households=3, need=need
    )
    assert set(rules.keys()) == {
        "R1 — proportional claims",
        "R2 — capped proportional",
        "R3 — market",
        "R4 — egalitarian",
        "R5 — runway-maximin",
    }
    assert tdag_all > 0


def test_institution_experiment_batch_invariance(app_mod):
    kwargs = dict(
        draws=400, seed=20261112, n_households=20, need=1.0, horizon=12.0,
        sigma_low=0.55, sigma_high=0.95, b_logmean=0.0, b_logsd=0.15,
        wealth_median=3.0, wealth_logsd=0.35, weight_logsd=0.5,
    )
    sum_b100, _, meta_100 = app_mod.institution_experiment(batch_size=100, **kwargs)
    sum_b400, _, meta_400 = app_mod.institution_experiment(batch_size=400, **kwargs)

    assert meta_100["shortage_draws"] == meta_400["shortage_draws"]
    pd.testing.assert_frame_equal(
        sum_b100.sort_values(["case", "institution"]).reset_index(drop=True),
        sum_b400.sort_values(["case", "institution"]).reset_index(drop=True),
        rtol=1e-12,
        atol=1e-12,
    )