"""FloorplanQA publication scorer (v1.0).

Standalone port of the scoring code in the authors' aggregation notebook
(`results_agg.ipynb`, research repo commit cac3906) that produced the main
JSON-only accuracy tables of the ICML 2026 paper. Behaviour is kept
identical to the notebook, including its quirks; they are documented in
eval_logs/README.md.

Only `shortest_path` collision validity needs the layouts and the
repository's pathfinder (src/qa_generation); every other grade needs just the
response text and the reference answer.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

SCORER_VERSION = "1.0"

TASKS = ["pair_distance", "placement", "repositioning", "free_space",
         "obstruction", "view_angle", "max_box", "shortest_path"]
COHORTS = ["kitchens", "living_rooms", "bedrooms", "hssd_data_simplified"]
NUMERIC_TASKS = {"pair_distance": 0.02, "view_angle": 0.02, "max_box": 0.02,
                 "repositioning": 0.02, "free_space": 0.05}
FRECHET_THRESHOLD_M = 0.6
PATH_CLEARANCE_M = 0.1

# Cohort name in the evaluation -> folder in the Hugging Face layout release
# (OldDelorean/FloorplanQA-Layouts, layouts/<folder>/room_<id>.json).
LAYOUT_FOLDER = {"kitchens": "kitchen", "living_rooms": "living_room",
                 "bedrooms": "bedroom", "hssd_data_simplified": "hssd"}


# --------------------------------------------------------------------------
# Provider records
# --------------------------------------------------------------------------

def read_record(rec: dict) -> dict:
    """Normalise one raw provider record.

    Returns layout_id, text, finish_reason, reported_model, created,
    failure (none | length | no_content | api_error) and `retained`.
    `retained` reproduces the notebook's rule for which records enter the
    "valid" denominator; it is intentionally not the same as failure == none
    (e.g. Claude max_tokens stops were not filtered by the notebook).
    """
    out = dict(text=None, finish_reason=None, reported_model=None, created=None,
               failure="none", retained=True)

    if "key" in rec:  # Gemini batch
        out["layout_id"] = int(rec["key"].replace("request-", ""))
        resp = rec.get("response") or {}
        out["reported_model"] = resp.get("modelVersion")
        cands = resp.get("candidates") or []
        if not cands:
            out.update(failure="api_error", retained=False)
            return out
        cand = cands[0]
        out["finish_reason"] = cand.get("finishReason")
        parts = (cand.get("content") or {}).get("parts")
        if not parts:
            out.update(failure="length" if out["finish_reason"] == "MAX_TOKENS" else "no_content",
                       retained=False)
            return out
        out["text"] = parts[0].get("text")
        if out["finish_reason"] == "MAX_TOKENS":
            out.update(failure="length", retained=False)
        return out

    out["layout_id"] = int(rec["custom_id"].replace("request-", ""))

    if "result" in rec:  # Anthropic message batch
        msg = rec["result"].get("message")
        if msg is None:
            out.update(failure="api_error", retained=False)
            return out
        out["reported_model"] = msg.get("model")
        out["finish_reason"] = msg.get("stop_reason")
        out["text"] = "\n".join(p["text"] for p in msg["content"] if p["type"] == "text")
        if out["finish_reason"] == "max_tokens":
            out["failure"] = "length"  # still retained, as in the notebook
        return out

    resp = rec.get("response") or {}
    if "body" in resp:  # OpenAI batch API
        body = resp["body"]
        if rec.get("error") or resp.get("status_code", 200) != 200 or not body.get("choices"):
            out.update(failure="api_error", retained=False)
            return out
        out["reported_model"], out["created"] = body.get("model"), body.get("created")
        choice = body["choices"][0]
    else:  # OpenAI-compatible endpoint (Nebius)
        if not resp.get("choices"):
            out.update(failure="api_error", retained=False)
            return out
        out["reported_model"], out["created"] = resp.get("model"), resp.get("created")
        choice = resp["choices"][0]
    out["finish_reason"] = choice.get("finish_reason")
    out["text"] = choice["message"].get("content")
    if out["finish_reason"] == "length":
        out.update(failure="length", retained=False)
    return out


def load_responses(path) -> tuple[dict, dict, dict]:
    """Read a response JSONL file.

    Returns (used, n_records, all_failures):
      used[layout_id]   -> (line_no, normalised record) of the record the
                           notebook used: the LAST retained record per id.
      n_records[id]     -> number of records for that id in the file.
      last_any[id]      -> (line_no, normalised record) of the last record
                           of any kind, used to report failures.
    """
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    used, n_records, last_any = {}, {}, {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if not line.strip():
                continue
            r = read_record(json.loads(line))
            i = r["layout_id"]
            n_records[i] = n_records.get(i, 0) + 1
            last_any[i] = (line_no, r)
            if r["retained"]:
                used[i] = (line_no, r)
    return used, n_records, last_any


# --------------------------------------------------------------------------
# Parsers (verbatim regexes from the notebook)
# --------------------------------------------------------------------------

_NUM_PATTERNS = [r'\**Final answer\**:\s*\**([0-9eE\.\-+]+)\**',
                 r'The final answer is\s+\$?\\boxed\{([0-9eE\.\-+]+)\}\$?']
_PLACEMENT_PATTERNS = [r'\**Final answer\**:\s*(.*)',
                       r'The final answer is\s+\$?\\boxed\{(.*?)\}\$?']
_VIS_PATTERN = r"(?:The final answer is:|(?:\*{0,2})Final answer(?:\*{0,2})):\s*(\[.*?\])"
_PATH_PATTERN = r'\**Final answer\**:\s*`?\\?\(?\\?\[\s*((?:\([^)]+\)\s*,?\s*)+)\s*\\?\]\)?`?'
_POINT_PATTERN = r'\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)'


def _after_think(text: str) -> str:
    return text.split("</think>")[-1]


def parse_numeric(text):
    """Number after 'Final answer:' (or in \\boxed{}); float or None."""
    if not text:
        return None
    t = _after_think(text)
    for p in _NUM_PATTERNS:
        m = re.search(p, t)
        if m:
            try:
                return float(m.group(1).strip("."))
            except ValueError:  # pd.to_numeric(errors="coerce") -> NaN
                return None
    return None


def parse_placement(text):
    if not text:
        return None
    t = _after_think(text)
    for p in _PLACEMENT_PATTERNS:
        m = re.search(p, t)
        if m:
            return m.group(1).rstrip(".,?! ").strip()
    return None


def parse_visibility(text):
    if not text:
        return None
    m = re.search(_VIS_PATTERN, text, re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    inner = m.group(1).strip("[]").strip()
    if not inner:
        return []
    return [x.strip().strip("'\"") for x in inner.split(",")]


def parse_path(text):
    if not text:
        return None
    m = re.search(_PATH_PATTERN, text, flags=re.IGNORECASE)
    if not m:
        return None
    return [(float(x), float(y)) for x, y in re.findall(_POINT_PATTERN, m.group(1))]


PARSERS = {**{t: parse_numeric for t in NUMERIC_TASKS},
           "placement": parse_placement, "obstruction": parse_visibility,
           "shortest_path": parse_path}


# --------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------

def grade_numeric(reference: float, pred, tol: float) -> bool:
    """numpy.isclose(reference, pred, rtol=tol, atol=tol), as published:
    |reference - pred| <= tol + tol * |pred|."""
    if pred is None or math.isnan(pred):
        return False
    return abs(reference - pred) <= tol + tol * abs(pred)


def grade_numeric_relative_only(reference: float, pred, tol: float) -> bool:
    """Strictly relative alternative: |reference - pred| <= tol * |reference|."""
    if pred is None or math.isnan(pred):
        return False
    return abs(reference - pred) <= tol * abs(reference)


def grade_placement(reference, pred) -> bool:
    # Notebook: prediction.fillna('').str.lower() == 'true', compared to the
    # boolean reference. Any non-'true' answer (including no match) is False.
    ref = str(reference).strip().lower() == "true"
    return ((pred or "").lower() == "true") == ref


def grade_visibility(reference: str, pred) -> bool:
    if pred is None:
        return False
    ref = ast.literal_eval(reference)
    return isinstance(ref, list) and set(ref) == set(pred)


def frechet(pred, reference: str):
    """Discrete Fréchet distance between predicted and reference paths, or
    None when either has fewer than two points (graded as wrong)."""
    import shapely
    from shapely.geometry import LineString
    ref = ast.literal_eval(reference)
    if pred is None or len(pred) <= 1 or len(ref) <= 1:
        return None
    return float(shapely.frechet_distance(LineString(pred), LineString(ref)))


def path_collision_free(pred, layout: dict, start_label: str, goal_label: str) -> bool:
    """Collision validity at 0.1 m clearance using the repository pathfinder."""
    if pred is None:
        return False
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.qa_generation.shortest_path.pathfinder import (
        find_path_room_constrained_blocked, is_path_valid)
    from src.qa_generation.utils import merge_objects_and_openings
    objects = merge_objects_and_openings(layout)
    _, room_poly, obstacles, *_ = find_path_room_constrained_blocked(
        layout, objects, start_label=start_label, goal_label=goal_label,
        clearance=PATH_CLEARANCE_M)
    return bool(is_path_valid(pred, room_poly, obstacles))


def grade_question(task: str, ref_row: dict, text, layout: dict | None = None) -> dict:
    """Parse and grade one response text against one reference row.

    Returns parsed_prediction (JSON-serialisable), parse_status, grade,
    grade_relative_only (numeric tasks), frechet_distance and
    path_collision_free (shortest_path).
    """
    pred = PARSERS[task](text)
    out = dict(parsed_prediction=pred, parse_status="parsed" if pred is not None else "no_match",
               grade=False, grade_relative_only=None, frechet_distance=None,
               path_collision_free=None)
    ref = ref_row["answer"]
    if task in NUMERIC_TASKS:
        tol = NUMERIC_TASKS[task]
        ref = float(ref)
        out["grade"] = grade_numeric(ref, pred, tol)
        out["grade_relative_only"] = grade_numeric_relative_only(ref, pred, tol)
    elif task == "placement":
        out["grade"] = grade_placement(ref, pred)
    elif task == "obstruction":
        out["grade"] = grade_visibility(ref, pred)
    elif task == "shortest_path":
        d = frechet(pred, ref)
        out["frechet_distance"] = d
        out["grade"] = d is not None and d < FRECHET_THRESHOLD_M
        if layout is not None:
            out["path_collision_free"] = path_collision_free(
                pred, layout, ref_row["object_1"], ref_row["object_2"])
    return out


def layout_path(layouts_dir, cohort: str, layout_id: int) -> Path:
    return Path(layouts_dir) / LAYOUT_FOLDER[cohort] / f"room_{layout_id}.json"


def _grade_job(args):
    task, ref_row, text, lpath = args
    layout = json.loads(Path(lpath).read_text()) if lpath else None
    return grade_question(task, ref_row, text, layout)


def score_file(task: str, cohort: str, response_file, references, layouts_dir=None,
               processes: int = 1) -> list[dict]:
    """Grade every benchmark question of one (task, cohort, model) run.

    `references` is the list of reference rows (dicts from
    references/<task>/<cohort>.csv). One output row per benchmark question,
    including questions with no usable response (failure != none, graded wrong).
    Path collision validity is computed only when `layouts_dir` is given.
    """
    used, n_records, last_any = load_responses(response_file)
    jobs, rows = [], []
    for ref in references:
        lid = int(ref["layout_id"])
        line_no, rec = used.get(lid) or last_any.get(lid) or (None, None)
        in_valid = lid in used
        row = dict(layout_id=lid, n_records=n_records.get(lid, 0),
                   record_line=line_no if rec else None,
                   failure=rec["failure"] if rec else "missing",
                   finish_reason=rec["finish_reason"] if rec else None,
                   reported_model=rec["reported_model"] if rec else None,
                   created=rec["created"] if rec else None,
                   in_valid_denominator=in_valid, reference=ref["answer"])
        rows.append(row)
        text = rec["text"] if in_valid else None
        lpath = (layout_path(layouts_dir, cohort, lid)
                 if (layouts_dir and task == "shortest_path" and in_valid) else None)
        jobs.append((task, ref, text, lpath))
    if processes > 1 and task == "shortest_path":
        from multiprocessing import get_context
        with get_context("fork").Pool(processes) as pool:
            graded = pool.map(_grade_job, jobs, chunksize=8)
    else:
        graded = [_grade_job(j) for j in jobs]
    for row, g in zip(rows, graded):
        row.update(g)
        if not row["in_valid_denominator"]:
            # Questions without a retained response never enter the notebook's
            # joined frame, so they can only count as wrong (this matters for
            # Placement, where a missing answer would otherwise "match" False).
            row.update(grade=False, grade_relative_only=None if task not in NUMERIC_TASKS else False,
                       parse_status="not_scored")
            if task == "shortest_path" and layouts_dir:
                row["path_collision_free"] = False
    return rows


def table_round(pct: float) -> float:
    """Rounding used for the paper tables: the notebook stored percentages
    rounded to 2 decimals, which were then shown with 1 decimal."""
    return round(round(pct, 2), 1)


def summarize(rows: list[dict]) -> dict:
    """Published table metrics for one (task, cohort, model) run, in percent.

    accuracy_full  = correct / all benchmark questions
    accuracy_valid = correct / questions with a retained response
    dropped_pct    = questions without a retained response / all questions
                     (the appendix "token limit" tables)
    For shortest_path, `grade` is the Fréchet criterion; collision validity is
    reported as *_collision_free when computed.
    """
    n = len(rows)
    valid = [r for r in rows if r["in_valid_denominator"]]
    nv = len(valid)
    out = dict(n_questions=n, n_valid=nv,
               accuracy_full=100 * sum(r["grade"] for r in rows) / n,
               accuracy_valid=100 * sum(r["grade"] for r in valid) / nv if nv else 0.0,
               dropped_pct=100 * (n - nv) / n)
    if rows and rows[0].get("path_collision_free") is not None:
        out["collision_free_full"] = 100 * sum(bool(r["path_collision_free"]) for r in rows) / n
        out["collision_free_valid"] = (100 * sum(bool(r["path_collision_free"]) for r in valid) / nv
                                       if nv else 0.0)
    return out
