import numpy as np

from fairaudit.audit import run_audit
from fairaudit.synthetic import (evaluate_attribution, make_synthetic, run_experiment,
                                 synthetic_spec)


def test_no_bias_without_injection():
    ds = make_synthetic(3000, seed=1)
    rows, _, _ = run_audit(ds, synthetic_spec(0.0, 2), seed=0, pair_terms=False, do_matching=False)
    inj = [r for r in rows if r["stage"].endswith("inject_bias")][0]
    assert abs(inj["PFSPD"]) < 0.05


def test_injected_stage_is_found_at_strong_bias():
    ds = make_synthetic(4000, seed=2)
    rows, _, _ = run_audit(ds, synthetic_spec(1.0, 2), seed=0, pair_terms=False, do_matching=False)
    top = max(rows, key=lambda r: abs(r["PFSPD"]))
    assert top["stage"].endswith("inject_bias")
    assert top["PFSPD"] < 0  # unprivileged group gets fewer positive predictions


def test_experiment_runs_small():
    df = run_experiment(strengths=(0.0, 1.0), positions=(1,), n_seeds=3, n=1500)
    res = evaluate_attribution(df)
    assert set(res["strength"]) == {0.0, 1.0}
    assert res.loc[res.strength == 1.0, "localised_by_PF"].iloc[0] >= 2 / 3


def test_probe_spec_orders_stages():
    from fairaudit.synthetic import probe_spec
    keys = lambda s: [k for k, _ in s.stages]
    assert keys(probe_spec(0.5, "none", "none")) == ["impute", "standard", "inject_bias"]
    assert keys(probe_spec(0.5, "selectk", "after")) == ["impute", "standard", "inject_bias", "selectk"]
    assert keys(probe_spec(0.5, "pca", "before")) == ["impute", "standard", "pca", "inject_bias"]


def test_probe_experiment_small():
    from fairaudit.synthetic import evaluate_probe, run_probe_experiment
    df = run_probe_experiment(strengths=(0.0, 1.0), probes=("minmax",), wheres=("after",), n_seeds=2, n=1500)
    res = evaluate_probe(df)
    assert set(res.probe) == {"none", "minmax"}
    assert (res[res.strength == 1.0].localised_by_PF == 1.0).all()
    assert res[res.strength == 0.0].PF_SPD_at_injected.abs().max() == 0.0
