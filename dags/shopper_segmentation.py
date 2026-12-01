"""Weekly segmentation of online shopping sessions with K-Means.

Same flow as the course's Airflow Lab 1 (load, preprocess, fit K-Means for a
range of k, pick k with the elbow method, use the model), with:
- a data check that branches to a failing task when the input is broken
- one mapped task per k, run in parallel
- the final model trained with the chosen k and saved with its preprocessing
- file paths in XCom instead of pickled DataFrames
"""

import re
import shutil
from datetime import datetime, timedelta

from airflow.sdk import Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

from src.settings import DATA_PATH, RESULTS_DIR, SEGMENTS, WORK_DIR


def run_dir():
    run_id = get_current_context()["run_id"]
    return WORK_DIR / "runs" / re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)


@dag(
    dag_id="shopper_segmentation",
    description="Segment shopping sessions with K-Means, picking k with the elbow method",
    schedule="@weekly",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"owner": "Het415", "retries": 2, "retry_delay": timedelta(seconds=30)},
    params={
        "k_min": Param(2, type="integer", minimum=2, description="Smallest number of segments to try"),
        "k_max": Param(10, type="integer", maximum=20, description="Largest number of segments to try"),
        "simulate_bad_data": Param(False, type="boolean", description="Corrupt some rows to see the data check fail"),
    },
    tags=["mlops-lab", "segmentation"],
)
def shopper_segmentation():
    @task
    def load_sessions():
        from src import segmentation as seg

        params = get_current_context()["params"]
        return seg.load_sessions(DATA_PATH, run_dir(), simulate_bad_data=params["simulate_bad_data"])

    @task.branch
    def check_data(loaded):
        from src import segmentation as seg

        problems = seg.check_data(loaded["path"])
        get_current_context()["ti"].xcom_push(key="problems", value=problems)
        if problems:
            for problem in problems:
                print(f"data problem: {problem}")
            return "stop_bad_data"
        print(f"{loaded['rows']} sessions passed the data check")
        return "prepare_features"

    @task(retries=0)
    def stop_bad_data():
        problems = get_current_context()["ti"].xcom_pull(task_ids="check_data", key="problems")
        raise AirflowFailException(f"input data failed the check: {problems}")

    @task
    def prepare_features(loaded):
        from src import segmentation as seg

        return seg.prepare_features(loaded["path"], run_dir())

    @task
    def k_values(prepared):
        params = get_current_context()["params"]
        if params["k_max"] <= params["k_min"]:
            raise AirflowFailException("k_max has to be larger than k_min")
        return list(range(params["k_min"], params["k_max"] + 1))

    @task(map_index_template="{{ k_label }}")
    def fit_kmeans(prepared, k):
        from src import segmentation as seg

        get_current_context()["k_label"] = f"k={k}"
        return seg.fit_kmeans(prepared["history_features"], k)

    @task
    def choose_k(results):
        from src import segmentation as seg

        choice = seg.choose_k(list(results))
        print(f"elbow k={choice['elbow_k']}, best silhouette k={choice['best_silhouette_k']}, using k={choice['chosen_k']}")
        return choice

    @task
    def train_final_model(prepared, choice):
        from src import segmentation as seg

        return seg.train_final_model(prepared, choice["chosen_k"], run_dir())

    @task
    def assign_segments(prepared, model):
        from src import segmentation as seg

        return seg.assign_segments(model["model_path"], prepared, run_dir())

    @task(outlets=[SEGMENTS])
    def publish_results(prepared, choice, model, assigned):
        import pandas as pd

        from src import charts
        from src import segmentation as seg

        profile = seg.profile_segments(assigned["segments"])
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        latest = WORK_DIR / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        shutil.copy(assigned["segments"], latest / "segments.csv")
        shutil.copy(model["model_path"], latest / "model.joblib")

        metrics = {
            "data": {
                "history_sessions": prepared["history_rows"],
                "new_sessions": prepared["new_rows"],
                "history_months": "Feb to Oct",
                "new_months": "Nov and Dec",
            },
            "k_selection": choice,
            "final_model": {"k": model["k"], "sse": round(model["sse"], 2)},
            "segments": profile["segments"],
            "overall": profile["overall"],
        }
        seg.save_json(metrics, RESULTS_DIR / "metrics.json")
        pd.DataFrame(profile["segments"]).to_csv(RESULTS_DIR / "segment_profiles.csv", index=False)
        charts.plot_k_selection(choice, RESULTS_DIR / "k_selection.png")
        charts.plot_segments(profile, RESULTS_DIR / "segment_purchase_rates.png")
        return {"chosen_k": choice["chosen_k"], "segments_file": str(latest / "segments.csv")}

    loaded = load_sessions()
    branch = check_data(loaded)
    prepared = prepare_features(loaded)
    branch >> [prepared, stop_bad_data()]

    sweep = fit_kmeans.partial(prepared=prepared).expand(k=k_values(prepared))
    choice = choose_k(sweep)
    model = train_final_model(prepared, choice)
    assigned = assign_segments(prepared, model)
    publish_results(prepared, choice, model, assigned)


shopper_segmentation()
