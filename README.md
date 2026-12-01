# Airflow Lab: Orchestrating a Shopper Segmentation Pipeline

![Airflow pipeline](https://github.com/Het415/MLOps_airflow_lab/actions/workflows/airflow.yml/badge.svg)

A model is only one step of a pipeline: data has to be loaded and checked, features prepared, candidates trained and compared, the winner saved and applied, and the whole thing rerun on a schedule. Apache Airflow describes that pipeline as a DAG of tasks, runs each task in the right order, retries what fails, and shows every run in a UI.

This lab redoes the course's Airflow Lab 1 ([Labs/Airflow_Labs/Lab_1](https://github.com/Het415/MLOps/tree/main/Labs/Airflow_Labs/Lab_1)) with Airflow 3.4. It keeps the original's idea (cluster customers with K-Means and pick the number of clusters with the elbow method) on a different dataset, fixes two bugs in the original's model code, and uses more of what Airflow offers.

```mermaid
flowchart LR
    load_sessions --> check_data
    check_data -- data is fine --> prepare_features
    check_data -- problems found --> stop_bad_data
    prepare_features --> k_values
    k_values --> fit_kmeans["fit_kmeans<br/>one task per k"]
    fit_kmeans --> choose_k --> train_final_model --> assign_segments --> publish_results
    publish_results -. "updates Asset shopper_segments" .-> segment_report["segment_report DAG"]
```

![Airflow run graph with the mapped fit_kmeans tasks](results/airflow_run_graph.jpg)

## What I changed from the original lab

| | Original | This version |
|---|---|---|
| **Dataset** | Credit card customers (`file.csv`, 8,950 rows); 3 columns used: `BALANCE`, `PURCHASES`, `CREDIT_LIMIT` | UCI Online Shoppers Purchasing Intention: 12,330 browsing sessions, 9 behaviour columns used. The purchase flag is kept out of the clustering and used afterwards to see which segments buy |
| **Preprocessing** | `dropna` and `MinMaxScaler` | `log1p` on the skewed page counts and durations, then `StandardScaler`, fit on February to October only |
| **Data check** | None | `check_data` is a branch task: missing columns, missing values, negative values, rates above 1, and both time periods present. Problems send the run to `stop_bad_data`, which fails it with the list of problems. A `simulate_bad_data` param shows this path |
| **Choosing k** | One task fits K-Means for k = 1 to 49 in a loop; the elbow method (`kneed`) picks k | Dynamic task mapping: one `fit_kmeans` task per k (2 to 10 by default, set by params), running in parallel and labelled `k=2`, `k=3`... in the UI. Each also computes a silhouette score. The elbow picks k as in the original, and silhouette is used only if there is no elbow |
| **Final model** | Saves the last model from the loop, which is k=49, not the k the elbow picked | Trains with the chosen k and saves it as one scikit-learn `Pipeline` together with its preprocessing |
| **Using the model** | Predicts the cluster of one test row using raw, unscaled values in a model trained on scaled data | Segments all 7,605 February to October sessions and the 4,725 November and December sessions from raw features; the saved pipeline scales them itself |
| **Data between tasks** | Pickled DataFrames, base64-encoded, sent through XCom (needs XCom pickling) | Files in a per-run folder; XCom carries only paths and small JSON dicts |
| **Airflow features** | `PythonOperator` tasks, no schedule, manual trigger | TaskFlow API (`@task`, `@task.branch`), params, a weekly schedule, retries, mapped tasks, and an Asset that triggers a second DAG, `segment_report`, whenever new segments are published |
| **Docker setup** | README says to download the official compose file (the steps still point at the 2.5.1 CeleryExecutor version) and add packages through `_PIP_ADDITIONAL_REQUIREMENTS`; a 110 KB `airflow.cfg` is committed | Official 3.4.0 compose file changed to LocalExecutor (no Redis, Celery worker or Flower), an image built from a `Dockerfile`, a configurable UI port, `setup.sh`, and `airflow.cfg` generated at setup instead of committed |
| **Outputs** | `model.sav` and a cluster number in the task log | `results/metrics.json`, segment profiles, two charts, and a Markdown report written by the second DAG |
| **Tests and CI** | None | 14 pytest tests, including regression tests for both original bugs. GitHub Actions runs the tests, runs both DAGs with `airflow dags test`, checks that bad data fails the run, and runs the full Docker Compose setup end to end |

### Things worth knowing

- **The original's two bugs.** Its loop leaves the k=49 model in the variable it saves, so the elbow choice is only printed. And it predicts with raw values on a model fit to min-max scaled data. Saving the preprocessing and the model as one pipeline makes the second mistake impossible. Both have a test.
- **Elbow and silhouette disagree.** The elbow is at k=4 and the best silhouette at k=3. I kept the original's rule (elbow) and report both. With k=4, the visitors who use administrative pages form two groups: one that also reads informational pages and one that doesn't.
- **Imports inside tasks.** Airflow re-parses DAG files every 30 seconds, so the DAG files import only Airflow at the top. pandas, scikit-learn and matplotlib are imported inside the tasks that use them.
- **Airflow 3 changes.** `DagBag.get_dag()` now reads from the metadata database, so the DAG tests read the parsed DAGs from `dagbag.dags` and need no database. `dags list` stays empty until the DAG processor (or `airflow dags reserialize`) has parsed the files.
- **Port 8080 may be taken.** Another Airflow on my machine already used it, so the port is a setting: `AIRFLOW_PORT=8081 ./setup.sh`.

## Dataset

- **Source:** [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), UCI Machine Learning Repository, [doi:10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q).
- **Paper:** Sakar, C. O., Polat, S. O., Katircioglu, M., and Kastro, Y. *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications 31, 6893 to 6908 (2019).
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **File:** `dags/data/online_shoppers_intention.csv`, unchanged from the UCI zip. 12,330 sessions, 18 columns, no missing values. 15.5% of sessions ended in a purchase.

Features used for clustering: `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration` (pages of each type and seconds spent on them), `PageValues`, `BounceRates` and `ExitRates`. The pipeline learns segments on sessions from February to October (7,605) and applies the model to November and December (4,725), the holiday season. The data has no January or April sessions.

## Results

All numbers are from `results/metrics.json`, written by the Docker Compose run.

### Choosing k

| k | SSE | Silhouette |
|---|---|---|
| 2 | 47971.44 | 0.2923 |
| 3 | 33836.41 | 0.3980 |
| 4 | 24299.46 | 0.3645 |
| 5 | 20382.71 | 0.3751 |
| 6 | 17986.49 | 0.3358 |
| 7 | 16407.67 | 0.3290 |
| 8 | 15054.09 | 0.3076 |
| 9 | 13858.53 | 0.3165 |
| 10 | 12836.34 | 0.3114 |

The elbow is at k=4 and the best silhouette at k=3; the pipeline uses k=4.

![k selection](results/k_selection.png)

### Segments

| Segment | My description | Share, Feb to Oct | Share, Nov and Dec | Admin pages (mean) | Info pages (mean) | Product pages (median) | Minutes on products (median) | Bounce rate (mean) | Page value (mean) | Purchase rate, Feb to Oct | Purchase rate, Nov and Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | bouncers | 0.0782 | 0.0612 | 0.04 | 0.01 | 1 | 0.00 | 0.1785 | 0.00 | 0.0034 | 0.0069 |
| 1 | researchers | 0.1684 | 0.2032 | 5.04 | 2.45 | 35 | 22.89 | 0.0076 | 8.36 | 0.1967 | 0.3042 |
| 2 | casual browsers | 0.4091 | 0.3992 | 0.09 | 0.05 | 11 | 5.38 | 0.0152 | 3.07 | 0.0759 | 0.1347 |
| 3 | account users | 0.3442 | 0.3365 | 3.87 | 0.04 | 22 | 11.82 | 0.0069 | 7.32 | 0.1688 | 0.2692 |

The overall purchase rate is 0.1226 from February to October and 0.2066 in November and December.

- **Bouncers** leave after about one page and almost never buy.
- **Casual browsers** are the largest group: a handful of product pages and nothing else.
- **Account users** visit several administrative pages and buy far more often than casual browsers. The dataset doesn't say which pages count as administrative; account and order pages are my guess, hence the name.
- **Researchers** also read informational pages, spend the longest on products, and buy the most.

The segment shares barely move in November and December, while every segment's purchase rate goes up. The segments describe *how* people browse, and the holiday season changes how often each kind of visit ends in a purchase.

![Purchase rate by segment](results/segment_purchase_rates.png)

### Runs in Airflow

- Unpausing `shopper_segmentation` made the scheduler create the latest weekly run by itself, and it succeeded. Publishing the segments updated the `shopper_segments` Asset, which started `segment_report` automatically.
- A manual run with `simulate_bad_data` set failed as intended: `check_data` found 50 missing page values and 50 negative durations, `stop_bad_data` failed with that list, and the other 7 tasks were skipped. No Asset was updated, so `segment_report` didn't run.
- Two manual runs in Docker produced identical `metrics.json` files, and a run outside Docker on macOS matched the Linux container exactly.

![Airflow overview: a successful scheduled run, the failed bad-data run, and the Asset event that triggered segment_report](results/airflow_overview.jpg)

`results/segment_report.md` is the report the second DAG wrote.

## How to run

### With Docker (the full Airflow setup)

Needs Docker Desktop or OrbStack with at least 4 GB of memory.

```bash
./setup.sh
```

If port 8080 is already in use, pick another one:

```bash
AIRFLOW_PORT=8081 ./setup.sh
```

Then start Airflow:

```bash
docker compose up -d
```

Open http://localhost:8080 (or your port) and log in with `airflow` / `airflow`. These are local development credentials from the compose file. Turn on `segment_report` and then `shopper_segmentation`: the scheduler starts the latest weekly run, and `segment_report` follows once the segments are published. Use **Trigger** with params to try other values of `k_min` and `k_max`, or `simulate_bad_data`. Outputs appear in `results/` and `working_data/` on your machine.

The same from the command line:

```bash
docker compose exec airflow-scheduler airflow dags unpause segment_report
```

```bash
docker compose exec airflow-scheduler airflow dags unpause shopper_segmentation
```

```bash
docker compose exec airflow-scheduler airflow dags trigger shopper_segmentation -c '{"simulate_bad_data": true}'
```

Stop it with `docker compose down`; add `-v` to also delete the Airflow database.

### Without Docker (tests and a single run)

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements-dev.txt --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt
```

```bash
pytest -q tests
```

```bash
export AIRFLOW_HOME=$PWD/.airflow AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags AIRFLOW__CORE__LOAD_EXAMPLES=False
```

```bash
airflow db migrate && airflow dags reserialize && airflow dags test shopper_segmentation
```

## Project structure

```
.
├── dags/
│   ├── shopper_segmentation.py     # the main DAG: load, check, prepare, one fit per k, choose, train, assign, publish
│   ├── segment_report.py           # second DAG, triggered by the shopper_segments Asset
│   ├── src/
│   │   ├── segmentation.py         # the pipeline steps as plain functions (paths in, small dicts out)
│   │   ├── charts.py               # k selection and purchase rate charts
│   │   └── settings.py             # paths and the Asset shared by both DAGs
│   └── data/
│       └── online_shoppers_intention.csv
├── tests/
│   ├── test_segmentation.py        # steps, data check, both original bugs
│   └── test_dags.py                # DAG structure, mapping, schedule, Asset
├── results/                        # metrics.json, segment profiles and report, charts, Airflow screenshots
├── docker-compose.yaml             # Airflow 3.4.0 with LocalExecutor, adapted from the official file
├── Dockerfile                      # official image plus the DAG's libraries
├── setup.sh                        # folders, .env, image build, database init
├── requirements-airflow.txt        # libraries baked into the image
├── requirements-dev.txt            # for tests and runs outside Docker
├── .github/workflows/airflow.yml   # CI: tests, dags test, bad-data check, Docker Compose end to end
└── README.md
```
