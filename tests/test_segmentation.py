import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import DATA_PATH

from src import segmentation as seg


def test_clean_data_passes_the_check():
    assert seg.check_data(DATA_PATH) == []


def test_bad_rows_are_caught(tmp_path):
    loaded = seg.load_sessions(DATA_PATH, tmp_path, simulate_bad_data=True)
    problems = seg.check_data(loaded["path"])
    assert any("PageValues" in p and "missing" in p for p in problems)
    assert any("ProductRelated_Duration" in p and "negative" in p for p in problems)


def test_missing_columns_are_caught(tmp_path):
    path = tmp_path / "broken.csv"
    pd.read_csv(DATA_PATH).drop(columns=["PageValues"]).to_csv(path, index=False)
    assert seg.check_data(path) == ["missing columns: ['PageValues']"]


def test_choose_k_uses_the_elbow():
    sse = [100, 40, 20, 17, 15, 14]
    results = [{"k": k, "sse": s, "silhouette": 0.3} for k, s in zip(range(2, 8), sse)]
    results[0]["silhouette"] = 0.9
    choice = seg.choose_k(results)
    assert choice["elbow_k"] == 4
    assert choice["chosen_k"] == 4
    assert choice["best_silhouette_k"] == 2


def test_choose_k_falls_back_to_silhouette_without_an_elbow():
    results = [{"k": k, "sse": 12 - 2 * k, "silhouette": 0.1 * (k == 5) + 0.2} for k in range(2, 7)]
    choice = seg.choose_k(results)
    assert choice["elbow_k"] is None
    assert choice["chosen_k"] == 5


@pytest.fixture
def pipeline_run(small_sessions, tmp_path):
    prepared = seg.prepare_features(small_sessions, tmp_path)
    model = seg.train_final_model(prepared, 3, tmp_path)
    return prepared, model


def test_final_model_uses_the_chosen_k(pipeline_run):
    # the original saved the k=49 model from the end of its loop, not the elbow choice
    _, model = pipeline_run
    assert joblib.load(model["model_path"]).named_steps["kmeans"].n_clusters == 3


def test_model_scales_raw_features_itself(pipeline_run):
    # the original predicted on raw test data with a model trained on scaled data
    prepared, model = pipeline_run
    pipeline = joblib.load(model["model_path"])
    raw = pd.read_csv(prepared["new_sessions"])[seg.FEATURES]
    by_hand = pipeline.named_steps["kmeans"].predict(pipeline.named_steps["prep"].transform(raw))
    assert np.array_equal(pipeline.predict(raw), by_hand)


def test_preprocessing_is_fit_on_history_only(pipeline_run):
    prepared, _ = pipeline_run
    history = np.load(prepared["history_features"])
    assert np.allclose(history.mean(axis=0), 0, atol=1e-6)
    assert prepared["history_rows"] == 1000 and prepared["new_rows"] == 500


def test_end_to_end_on_a_sample(small_sessions, tmp_path):
    prepared = seg.prepare_features(small_sessions, tmp_path)
    results = [seg.fit_kmeans(prepared["history_features"], k) for k in range(2, 6)]
    assert all(r["sse"] > 0 and -1 <= r["silhouette"] <= 1 for r in results)
    assert [r["sse"] for r in results] == sorted([r["sse"] for r in results], reverse=True)
    choice = seg.choose_k(results)
    model = seg.train_final_model(prepared, choice["chosen_k"], tmp_path)
    assigned = seg.assign_segments(model["model_path"], prepared, tmp_path)
    assert assigned["rows"] == 1500
    profile = seg.profile_segments(assigned["segments"])
    assert len(profile["segments"]) == choice["chosen_k"]
    assert sum(s["history_share"] for s in profile["segments"]) == pytest.approx(1, abs=1e-3)
    assert sum(s["new_share"] for s in profile["segments"]) == pytest.approx(1, abs=1e-3)
