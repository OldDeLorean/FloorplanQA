"""Recompute the paper's appendix accuracy tables from the raw logs.

Re-scores every raw response under eval_logs/responses/json_only with the
publication scorer and compares the result with the printed values in
eval_logs/published_tables/main_tables.csv (appendix tables
base/reasoning_models_accuracy_by_{full,valid} and *_token_limit).

    python eval_logs/scorer/reproduce_tables.py --tasks max_box repositioning
    python eval_logs/scorer/reproduce_tables.py --layouts /path/to/FloorplanQA-Layouts/layouts

Shortest Path collision validity needs the layouts
(https://huggingface.co/datasets/OldDelorean/FloorplanQA-Layouts); without
--layouts those cells are skipped. The raw responses are Git LFS files:
    git lfs pull --exclude="" --include="eval_logs/responses/json_only/**"
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import floorplanqa_scorer as scorer

EVAL_LOGS = Path(__file__).resolve().parents[1]
LFS_HINT = 'git lfs pull --exclude="" --include="eval_logs/responses/json_only/**"'


def read_csv(path: Path) -> list[dict]:
    """All rows of a CSV file as dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def response_file(template: str, task: str, cohort: str) -> Path:
    """Resolve a runs.csv response path template and check it is not an LFS pointer."""
    path = EVAL_LOGS / template.replace("<task>", task).replace("<cohort>", cohort)
    with open(path, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            raise SystemExit(f"{path} is a Git LFS pointer; run\n  {LFS_HINT}")
    return path


def recompute(published: list[dict], layouts, processes: int) -> dict:
    """Summary metrics for every (task, cohort, model) that appears in `published`."""
    templates = {
        run["model_id"].split("/")[-1]: run["response_files"]
        for run in read_csv(EVAL_LOGS / "runs.csv")
        if run["condition"] == "json_only"
    }
    summaries = {}
    for task, cohort, model in sorted({(p["task"], p["cohort"], p["model"]) for p in published}):
        references = read_csv(EVAL_LOGS / f"references/{task}/{cohort}.csv")
        rows = scorer.score_file(
            task,
            cohort,
            response_file(templates[model], task, cohort),
            references,
            layouts_dir=layouts,
            processes=processes,
        )
        summaries[task, cohort, model] = scorer.summarize(rows)
    return summaries


def compare(published: list[dict], summaries: dict) -> list[dict]:
    """One report row per printed cell that could be recomputed."""
    report = []
    for cell in published:
        summary = summaries[cell["task"], cell["cohort"], cell["model"]]
        metric = cell["metric"]
        if cell["criterion"] == "collision_free":
            metric = metric.replace("accuracy", "collision_free")
            if metric not in summary:
                continue  # needs --layouts
        value = summary[metric]
        report.append(
            {
                **cell,
                "recomputed": round(value, 2),
                "match": scorer.table_round(value) == float(cell["published"]),
            }
        )
    return report


def main():
    """Command-line entry point; exits with status 1 if any cell differs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tasks", nargs="*", default=scorer.TASKS, choices=scorer.TASKS)
    parser.add_argument(
        "--layouts", default=None, help="layouts/ folder of the Hugging Face layout release"
    )
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    parser.add_argument("--out", default=None, help="optional CSV with every compared cell")
    args = parser.parse_args()

    published = [
        cell
        for cell in read_csv(EVAL_LOGS / "published_tables/main_tables.csv")
        if cell["task"] in args.tasks
    ]
    report = compare(published, recompute(published, args.layouts, args.processes))

    counts = defaultdict(lambda: [0, 0])
    for cell in report:
        counts[cell["table"], cell["criterion"]][0] += cell["match"]
        counts[cell["table"], cell["criterion"]][1] += 1
        if not cell["match"]:
            print(
                f"DIFF {cell['table']} {cell['task']}/{cell['cohort']}/{cell['model']}: "
                f"published {cell['published']}, recomputed {cell['recomputed']:.2f}"
            )
    for (table, criterion), (ok, total) in sorted(counts.items()):
        print(f"{table:42s} {criterion:15s} {ok}/{total} cells match")
    n_ok = sum(ok for ok, _ in counts.values())
    print(f"TOTAL {n_ok}/{len(report)}")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
    raise SystemExit(0 if n_ok == len(report) else 1)


if __name__ == "__main__":
    main()
