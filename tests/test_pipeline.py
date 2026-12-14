import numpy as np
import pytest

from fairaudit.audit import run_audit
from fairaudit.configs import long_pipelines, short_pipelines, with_prerequisites
from fairaudit.pipeline import AuditPipeline
from fairaudit.stages import STAGE_REGISTRY


def test_flip_changes_sensitive_attribute(toy_adult_like):
    ds = toy_adult_like
    X = ds.X
    assert (ds.flip(X)["sex"] != X["sex"]).all()
    assert (ds.flip(ds.flip(X))["sex"] == X["sex"]).all()


@pytest.mark.parametrize("key", sorted(STAGE_REGISTRY))
def test_every_stage_runs_and_can_be_ablated(toy_adult_like, key):
    """Every stage fits, predicts and can be replaced (single-stage pipeline)."""
    spec = with_prerequisites("t_" + key, [key])
    rows, _, _ = run_audit(toy_adult_like, spec, seed=0, pair_terms=False, do_matching=False)
    assert len(rows) == 1 and rows[0]["n_test"] > 0


def test_long_pipelines_run(toy_adult_like):
    for spec in long_pipelines():
        rows, tmd, _ = run_audit(toy_adult_like, spec, seed=1, pair_terms=True, do_matching=False)
        assert len(rows) == len(spec.stages) >= 5
        total = sum(r["value"] for r in tmd)
        assert total == tmd[0]["errors_full"]  # TMD closure holds by construction


def test_audit_uses_one_test_set_for_all_counts(toy_adult_like):
    spec = with_prerequisites("p", ["impute", "onehot", "standard"])
    rows, _, _ = run_audit(toy_adult_like, spec, seed=0, pair_terms=False, do_matching=False)
    for r in rows:
        assert r["S0"] + r["S1"] + r["S2"] + r["S3"] == r["n_test"]
        assert r["S2"] + r["S3"] == r["errors_full"]
        assert r["accuracy_full"] == pytest.approx(1 - r["errors_full"] / r["n_test"])


def test_same_seed_same_result(toy_adult_like):
    spec = with_prerequisites("p", ["impute", "onehot", "smote"])
    a, _, _ = run_audit(toy_adult_like, spec, seed=5, pair_terms=False, do_matching=False)
    b, _, _ = run_audit(toy_adult_like, spec, seed=5, pair_terms=False, do_matching=False)
    assert [r["PFSPD"] for r in a] == [r["PFSPD"] for r in b]


def test_listwise_deletion_only_touches_training_data(toy_adult_like):
    ds = toy_adult_like
    Xtr, ytr, Xte, yte = ds.split(0)
    spec = with_prerequisites("d", ["drop_rows", "onehot"])
    pipe = AuditPipeline(spec, ds).fit(Xtr, ytr, 0)
    assert pipe.n_train < len(ytr)
    assert len(pipe.predict(Xte)) == len(Xte)  # all test rows still receive a prediction


def test_stage_without_prerequisites_raises_clear_error(toy_adult_like):
    from fairaudit.pipeline import PipelineSpec

    ds = toy_adult_like
    Xtr, ytr, _, _ = ds.split(0)
    with pytest.raises(ValueError, match="numeric"):
        AuditPipeline(PipelineSpec("bad", [("pca", {})]), ds).fit(Xtr, ytr, 0)


def test_unknown_replaced_stage_is_rejected(toy_adult_like):
    with pytest.raises(ValueError):
        AuditPipeline(with_prerequisites("p", ["impute"]), toy_adult_like, replaced=["nope"])
