import json
import shutil

import joblib
import pytest

from churn.retrain import retrain


@pytest.fixture()
def prod_dir(model_dir, tmp_path):
    d = tmp_path / "prod"
    shutil.copytree(model_dir, d)
    return d


def _version(d):
    return joblib.load(d / "model.joblib")["version"]


def test_bad_candidate_is_rejected_and_production_untouched(prod_dir):
    before = _version(prod_dir)
    report = retrain(prod_dir=prod_dir, max_iter=1)  # 1 tree << 30 trees
    assert report["promoted"] is False
    assert report["candidate"]["test_roc_auc"] < report["production"]["test_roc_auc"]
    assert _version(prod_dir) == before
    assert not (prod_dir / "archive").exists()


def test_promotion_archives_old_model_and_swaps_artifact(prod_dir):
    before = _version(prod_dir)
    report = retrain(prod_dir=prod_dir, max_iter=30, min_delta=-1.0)  # force promotion
    assert report["promoted"] is True
    assert _version(prod_dir) == report["candidate"]["version"] != before
    assert (prod_dir / "archive" / before / "model.joblib").exists()


def test_gate_requires_min_delta(prod_dir):
    report = retrain(prod_dir=prod_dir, max_iter=30, min_delta=1.0)  # impossible improvement
    assert report["promoted"] is False


def test_report_written_and_holdout_is_shared(prod_dir):
    report = retrain(prod_dir=prod_dir, max_iter=1)
    saved = json.loads((prod_dir / "retrain_report.json").read_text())
    assert saved["promoted"] == report["promoted"]
    assert saved["holdout_rows"] == len(json.loads((prod_dir / "holdout_idx.json").read_text()))


def test_retrain_without_production_model_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        retrain(prod_dir=tmp_path)
