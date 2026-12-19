"""Recompute the paper's main accuracy tables from the raw logs.

Re-scores every raw response under eval_logs/responses/json_only with the
publication scorer and compares the result to the camera-ready values in
eval_logs/published_tables/main_tables.csv (appendix tables
base/reasoning_models_accuracy_by_{full,valid} and *_token_limit).

    python eval_logs/scorer/reproduce_tables.py                    # all tasks
    python eval_logs/scorer/reproduce_tables.py --tasks max_box repositioning
    python eval_logs/scorer/reproduce_tables.py --layouts /path/to/FloorplanQA-Layouts/layouts

Shortest-path collision validity needs the layouts
(https://huggingface.co/datasets/OldDelorean/FloorplanQA-Layouts); without
--layouts those cells are skipped. Raw responses are Git LFS files: fetch them
first with `git lfs pull --exclude="" --include="eval_logs/responses/json_only/**"`.
"""
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import floorplanqa_scorer as S

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=S.TASKS, choices=S.TASKS)
    ap.add_argument("--layouts", default=None, help="layouts/ folder of the HF layout release")
    ap.add_argument("--processes", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=None, help="optional CSV with every compared cell")
    args = ap.parse_args()

    published = [r for r in csv.DictReader(open(ROOT / "published_tables/main_tables.csv"))
                 if r["task"] in args.tasks]
    needed = {(r["task"], r["cohort"], r["model"]) for r in published}
    files = {}
    for run in csv.DictReader(open(ROOT / "runs.csv")):
        if run["condition"] == "json_only":
            files[run["model_id"].split("/")[-1]] = run["response_files"]

    summaries = {}
    for task, cohort, stem in sorted(needed):
        refs = list(csv.DictReader(open(ROOT / f"references/{task}/{cohort}.csv")))
        resp = ROOT / files[stem].replace("<task>", task).replace("<cohort>", cohort)
        if resp.stat().st_size < 1024 and resp.read_bytes().startswith(b"version https://git-lfs"):
            raise SystemExit(f"{resp} is a Git LFS pointer; run "
                             '`git lfs pull --exclude="" --include="eval_logs/responses/json_only/**"` first')
        rows = S.score_file(task, cohort, resp, refs, layouts_dir=args.layouts,
                            processes=args.processes)
        summaries[(task, cohort, stem)] = S.summarize(rows)

    counts = defaultdict(lambda: [0, 0])
    report = []
    for p in published:
        s = summaries[(p["task"], p["cohort"], p["model"])]
        metric = p["metric"]
        if p["criterion"] == "collision_free":
            metric = metric.replace("accuracy", "collision_free")
            if metric not in s:
                continue  # needs --layouts
        mine = s[metric]
        ok = S.table_round(mine) == float(p["published"])
        counts[(p["table"], p["criterion"])][0] += ok
        counts[(p["table"], p["criterion"])][1] += 1
        report.append({**p, "recomputed": round(mine, 2), "match": ok})
        if not ok:
            print(f"DIFF {p['table']} {p['task']}/{p['cohort']}/{p['model']}: "
                  f"published {p['published']}, recomputed {mine:.2f}")

    for (table, crit), (ok, n) in sorted(counts.items()):
        print(f"{table:42s} {crit:15s} {ok}/{n} cells match")
    total_ok = sum(v[0] for v in counts.values())
    total = sum(v[1] for v in counts.values())
    print(f"TOTAL {total_ok}/{total}")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(report[0]))
            w.writeheader()
            w.writerows(report)
    raise SystemExit(0 if total_ok == total else 1)


if __name__ == "__main__":
    main()
