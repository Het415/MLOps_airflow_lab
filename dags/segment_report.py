"""Writes a readable segment report whenever shopper_segmentation publishes new segments.

Scheduled on the shopper_segments Asset instead of a clock, so it runs right
after the segmentation DAG updates it.
"""

import json
from datetime import datetime

from airflow.sdk import dag, task

from src.settings import RESULTS_DIR, SEGMENTS


@dag(
    dag_id="segment_report",
    description="Summarize the latest segments after shopper_segmentation updates them",
    schedule=[SEGMENTS],
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"owner": "Het415", "retries": 1},
    tags=["mlops-lab", "segmentation"],
)
def segment_report():
    @task(inlets=[SEGMENTS])
    def write_report():
        metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
        choice = metrics["k_selection"]
        lines = [
            "# Segment report",
            "",
            f"{metrics['data']['history_sessions']} sessions from {metrics['data']['history_months']} were segmented "
            f"and the model was applied to {metrics['data']['new_sessions']} sessions from {metrics['data']['new_months']}.",
            "",
            f"Chosen k: {choice['chosen_k']} ({choice['rule']}). Best silhouette was at k={choice['best_silhouette_k']}.",
            "",
            "| Segment | Share (Feb to Oct) | Share (Nov and Dec) | Product pages (median) | Page value (mean) | Bounce rate (mean) | Purchase rate (Feb to Oct) | Purchase rate (Nov and Dec) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s in metrics["segments"]:
            lines.append(
                f"| {s['segment']} | {s['history_share']:.1%} | {s['new_share']:.1%} | {s['median_product_pages']:.0f} | "
                f"{s['mean_page_value']:.2f} | {s['mean_bounce_rate']:.3f} | {s['history_purchase_rate']:.1%} | {s['new_purchase_rate']:.1%} |"
            )
        overall = metrics["overall"]
        lines += ["", f"Overall purchase rate: {overall['history_purchase_rate']:.1%} (Feb to Oct), {overall['new_purchase_rate']:.1%} (Nov and Dec)."]
        path = RESULTS_DIR / "segment_report.md"
        path.write_text("\n".join(lines) + "\n")
        print(path.read_text())

    write_report()


segment_report()
