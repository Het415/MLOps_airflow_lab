import pytest
from airflow.dag_processing.dagbag import DagBag
from conftest import DAGS_DIR


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAGS_DIR))


def test_dags_import_without_errors(dagbag):
    assert dagbag.import_errors == {}
    assert set(dagbag.dag_ids) == {"shopper_segmentation", "segment_report"}


def test_segmentation_tasks_and_order(dagbag):
    dag = dagbag.dags["shopper_segmentation"]
    assert set(dag.task_ids) == {
        "load_sessions",
        "check_data",
        "stop_bad_data",
        "prepare_features",
        "k_values",
        "fit_kmeans",
        "choose_k",
        "train_final_model",
        "assign_segments",
        "publish_results",
    }
    assert dag.get_task("check_data").downstream_task_ids == {"prepare_features", "stop_bad_data"}
    assert dag.get_task("choose_k").upstream_task_ids == {"fit_kmeans"}
    assert "publish_results" in dag.get_task("assign_segments").downstream_task_ids


def test_one_task_per_k(dagbag):
    fit = dagbag.dags["shopper_segmentation"].get_task("fit_kmeans")
    assert fit.is_mapped


def test_schedule_retries_and_params(dagbag):
    dag = dagbag.dags["shopper_segmentation"]
    assert dag.schedule == "@weekly"
    assert dag.timetable.expression == "0 0 * * 0"
    assert dag.catchup is False
    assert dag.default_args["retries"] == 2
    assert dag.get_task("stop_bad_data").retries == 0
    assert dag.params["k_min"] == 2 and dag.params["k_max"] == 10
    assert dag.params["simulate_bad_data"] is False


def test_report_runs_on_the_segments_asset(dagbag):
    publish = dagbag.dags["shopper_segmentation"].get_task("publish_results")
    assert [a.name for a in publish.outlets] == ["shopper_segments"]
    report = dagbag.dags["segment_report"]
    assert report.timetable.asset_triggered
