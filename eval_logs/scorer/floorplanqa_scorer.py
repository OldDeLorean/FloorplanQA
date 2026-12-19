"""FloorplanQA publication scorer (v1.0).

Standalone port of the scoring code that produced the JSON-only accuracy
tables of the ICML 2026 paper. Behaviour is kept identical to the original
aggregation notebook; the grading rules and denominators are documented in
eval_logs/README.md.

Only Shortest Path collision validity needs the layouts and the repository's
pathfinder (src/qa_generation); every other grade needs just the response
text and the reference answer.
"""

from __future__ import annotations

import ast
import gzip
import json
import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import shapely
from shapely.geometry import LineString

SCORER_VERSION = "1.0"

TASKS = [
    "pair_distance",
    "placement",
    "repositioning",
    "free_space",
    "obstruction",
    "view_angle",
    "max_box",
    "shortest_path",
]
COHORTS = ["kitchens", "living_rooms", "bedrooms", "hssd_data_simplified"]
NUMERIC_TASKS = {
    "pair_distance": 0.02,
    "view_angle": 0.02,
    "max_box": 0.02,
    "repositioning": 0.02,
    "free_space": 0.05,
}
FRECHET_THRESHOLD_M = 0.6
PATH_CLEARANCE_M = 0.1

# Cohort name in the evaluation -> folder in the Hugging Face layout release
# (OldDelorean/FloorplanQA-Layouts, layouts/<folder>/room_<id>.json).
LAYOUT_FOLDER = {
    "kitchens": "kitchen",
    "living_rooms": "living_room",
    "bedrooms": "bedroom",
    "hssd_data_simplified": "hssd",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
HTTP_OK = 200


# --------------------------------------------------------------------------
# Provider records
# --------------------------------------------------------------------------


def _drop(out: dict, failure: str) -> dict:
    out.update(failure=failure, retained=False)
    return out


def _read_gemini(rec: dict, out: dict) -> dict:
    out["layout_id"] = int(rec["key"].replace("request-", ""))
    resp = rec.get("response") or {}
    out["reported_model"] = resp.get("modelVersion")
    candidates = resp.get("candidates") or []
    if not candidates:
        return _drop(out, "api_error")
    out["finish_reason"] = candidates[0].get("finishReason")
    parts = (candidates[0].get("content") or {}).get("parts")
    if not parts:
        return _drop(out, "length" if out["finish_reason"] == "MAX_TOKENS" else "no_content")
    out["text"] = parts[0].get("text")
    if out["finish_reason"] == "MAX_TOKENS":
        return _drop(out, "length")
    return out


def _read_anthropic(rec: dict, out: dict) -> dict:
    message = rec["result"].get("message")
    if message is None:
        return _drop(out, "api_error")
    out["reported_model"] = message.get("model")
    out["finish_reason"] = message.get("stop_reason")
    out["text"] = "\n".join(p["text"] for p in message["content"] if p["type"] == "text")
    if out["finish_reason"] == "max_tokens":
        out["failure"] = "length"  # reported, but retained as in the original scorer
    return out


def _read_chat_completion(rec: dict, out: dict) -> dict:
    resp = rec.get("response") or {}
    if "body" in resp:  # OpenAI Batch API envelope
        failed = rec.get("error") or resp.get("status_code", HTTP_OK) != HTTP_OK
        resp = resp["body"]
        if failed:
            return _drop(out, "api_error")
    if not resp.get("choices"):
        return _drop(out, "api_error")
    out["reported_model"] = resp.get("model")
    out["created"] = resp.get("created")
    choice = resp["choices"][0]
    out["finish_reason"] = choice.get("finish_reason")
    out["text"] = choice["message"].get("content")
    if out["finish_reason"] == "length":
        return _drop(out, "length")
    return out


def read_record(rec: dict) -> dict:
    """Normalise one raw provider record.

    Returns layout_id, text, finish_reason, reported_model, created,
    failure (none | length | no_content | api_error) and `retained`.
    `retained` reproduces the original rule for which records enter the
    "completed answers" denominator. It is not the same as failure == "none":
    Claude responses that stopped at max_tokens were retained.
    """
    out = {
        "text": None,
        "finish_reason": None,
        "reported_model": None,
        "created": None,
        "failure": "none",
        "retained": True,
    }
    if "key" in rec:  # Gemini batch
        return _read_gemini(rec, out)
    out["layout_id"] = int(rec["custom_id"].replace("request-", ""))
    if "result" in rec:  # Anthropic message batch
        return _read_anthropic(rec, out)
    return _read_chat_completion(rec, out)  # OpenAI batch / OpenAI-compatible (Nebius)


def load_responses(path) -> tuple[dict, dict, dict]:
    """Read a response JSONL file (optionally gzipped).

    Returns (used, n_records, last_any), all keyed by layout_id:
      used      -> (line_no, record) graded for that question: the last
                   retained record in the file, as in the original scorer;
      n_records -> number of records for that question in the file;
      last_any  -> (line_no, record) of the last record of any kind, used to
                   report why a question has no retained record.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    used, n_records, last_any = {}, {}, {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if not line.strip():
                continue
            record = read_record(json.loads(line))
            layout_id = record["layout_id"]
            n_records[layout_id] = n_records.get(layout_id, 0) + 1
            last_any[layout_id] = (line_no, record)
            if record["retained"]:
                used[layout_id] = (line_no, record)
    return used, n_records, last_any


# --------------------------------------------------------------------------
# Parsers (regular expressions of the original scorer)
# --------------------------------------------------------------------------

_NUM_PATTERNS = [
    r"\**Final answer\**:\s*\**([0-9eE\.\-+]+)\**",
    r"The final answer is\s+\$?\\boxed\{([0-9eE\.\-+]+)\}\$?",
]
_PLACEMENT_PATTERNS = [
    r"\**Final answer\**:\s*(.*)",
    r"The final answer is\s+\$?\\boxed\{(.*?)\}\$?",
]
_VIS_PATTERN = r"(?:The final answer is:|(?:\*{0,2})Final answer(?:\*{0,2})):\s*(\[.*?\])"
_PATH_PATTERN = r"\**Final answer\**:\s*`?\\?\(?\\?\[\s*((?:\([^)]+\)\s*,?\s*)+)\s*\\?\]\)?`?"
_POINT_PATTERN = r"\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)"


def _after_think(text: str) -> str:
    return text.rsplit("</think>", maxsplit=1)[-1]


def parse_numeric(text):
    """Number after 'Final answer:' (or inside \\boxed{}), as float; None if absent."""
    if not text:
        return None
    tail = _after_think(text)
    for pattern in _NUM_PATTERNS:
        match = re.search(pattern, tail)
        if match:
            try:
                return float(match.group(1).strip("."))
            except ValueError:  # e.g. "1.2.3": not a number, graded as wrong
                return None
    return None


def parse_placement(text):
    """Text after 'Final answer:' (or inside \\boxed{}); None if absent."""
    if not text:
        return None
    tail = _after_think(text)
    for pattern in _PLACEMENT_PATTERNS:
        match = re.search(pattern, tail)
        if match:
            return match.group(1).rstrip(".,?! ").strip()
    return None


def parse_visibility(text):
    """List of object labels after 'Final answer:'; None if absent."""
    if not text:
        return None
    match = re.search(_VIS_PATTERN, text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    inner = match.group(1).strip("[]").strip()
    if not inner:
        return []
    return [label.strip().strip("'\"") for label in inner.split(",")]


def parse_path(text):
    """List of (x, y) points after 'Final answer:'; None if absent."""
    if not text:
        return None
    match = re.search(_PATH_PATTERN, text, flags=re.IGNORECASE)
    if not match:
        return None
    return [(float(x), float(y)) for x, y in re.findall(_POINT_PATTERN, match.group(1))]


PARSERS = {
    **dict.fromkeys(NUMERIC_TASKS, parse_numeric),
    "placement": parse_placement,
    "obstruction": parse_visibility,
    "shortest_path": parse_path,
}


# --------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------


def grade_numeric(reference: float, pred, tol: float) -> bool:
    """Published rule, numpy.isclose(reference, pred, rtol=tol, atol=tol):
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
    """The answer counts as True only if it is exactly 'true' (case-insensitive)."""
    expected = str(reference).strip().lower() == "true"
    return ((pred or "").lower() == "true") == expected


def grade_visibility(reference: str, pred) -> bool:
    """Same set of object labels as the reference list."""
    if pred is None:
        return False
    expected = ast.literal_eval(reference)
    return isinstance(expected, list) and set(expected) == set(pred)


def frechet(pred, reference: str):
    """Discrete Fréchet distance between predicted and reference paths, or
    None when either has fewer than two points (graded as wrong)."""
    expected = ast.literal_eval(reference)
    if pred is None or len(pred) <= 1 or len(expected) <= 1:
        return None
    return float(shapely.frechet_distance(LineString(pred), LineString(expected)))


def path_collision_free(pred, layout: dict, start_label: str, goal_label: str) -> bool:
    """Collision validity at 0.1 m clearance, using the repository pathfinder."""
    if pred is None:
        return False
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    # Imported here so that every other grade works without the repository code.
    # pylint: disable=import-outside-toplevel
    from src.qa_generation.shortest_path.pathfinder import (
        find_path_room_constrained_blocked,
        is_path_valid,
    )
    from src.qa_generation.utils import merge_objects_and_openings

    objects = merge_objects_and_openings(layout)
    _, room_poly, obstacles, *_ = find_path_room_constrained_blocked(
        layout, objects, start_label=start_label, goal_label=goal_label, clearance=PATH_CLEARANCE_M
    )
    return bool(is_path_valid(pred, room_poly, obstacles))


def grade_question(task: str, ref_row: dict, text, layout: dict | None = None) -> dict:
    """Parse and grade one response text against one reference row.

    Returns parsed_prediction, parse_status, grade, grade_relative_only
    (numeric tasks), frechet_distance and path_collision_free (shortest_path;
    the latter only when `layout` is given).
    """
    pred = PARSERS[task](text)
    out = {
        "parsed_prediction": pred,
        "parse_status": "parsed" if pred is not None else "no_match",
        "grade": False,
        "grade_relative_only": None,
        "frechet_distance": None,
        "path_collision_free": None,
    }
    reference = ref_row["answer"]
    if task in NUMERIC_TASKS:
        tol = NUMERIC_TASKS[task]
        out["grade"] = grade_numeric(float(reference), pred, tol)
        out["grade_relative_only"] = grade_numeric_relative_only(float(reference), pred, tol)
    elif task == "placement":
        out["grade"] = grade_placement(reference, pred)
    elif task == "obstruction":
        out["grade"] = grade_visibility(reference, pred)
    elif task == "shortest_path":
        distance = frechet(pred, reference)
        out["frechet_distance"] = distance
        out["grade"] = distance is not None and distance < FRECHET_THRESHOLD_M
        if layout is not None:
            out["path_collision_free"] = path_collision_free(
                pred, layout, ref_row["object_1"], ref_row["object_2"]
            )
    return out


def layout_path(layouts_dir, cohort: str, layout_id: int) -> Path:
    """Path of a layout in the Hugging Face release folder."""
    return Path(layouts_dir) / LAYOUT_FOLDER[cohort] / f"room_{layout_id}.json"


def _grade_job(job: tuple) -> dict:
    task, ref_row, text, layout_file = job
    layout = json.loads(Path(layout_file).read_text(encoding="utf-8")) if layout_file else None
    return grade_question(task, ref_row, text, layout)


def _ungraded(task: str, with_path_validity: bool) -> dict:
    """Grade fields of a question without a retained response: always wrong."""
    return {
        "parsed_prediction": None,
        "parse_status": "not_scored",
        "grade": False,
        "grade_relative_only": False if task in NUMERIC_TASKS else None,
        "frechet_distance": None,
        "path_collision_free": False if with_path_validity else None,
    }


def _question_row(layout_id: int, responses: tuple, reference) -> tuple[dict, dict | None]:
    """Response metadata of one question and the record to grade (None if not retained)."""
    used, n_records, last_any = responses
    line_no, record = used.get(layout_id) or last_any.get(layout_id) or (None, None)
    row = {
        "layout_id": layout_id,
        "n_records": n_records.get(layout_id, 0),
        "record_line": line_no,
        "failure": record["failure"] if record else "missing",
        "finish_reason": record["finish_reason"] if record else None,
        "reported_model": record["reported_model"] if record else None,
        "created": record["created"] if record else None,
        "in_valid_denominator": layout_id in used,
        "reference": reference,
    }
    return row, record if layout_id in used else None


def _grade_jobs(jobs: list[tuple], processes: int) -> list[dict]:
    """Grade jobs in order; path validity is slow, so it may use a process pool."""
    if processes > 1 and any(job[3] for job in jobs):
        with Pool(processes) as pool:
            return pool.map(_grade_job, jobs, chunksize=8)
    return [_grade_job(job) for job in jobs]


def score_file(  # pylint: disable=too-many-arguments
    task: str,
    cohort: str,
    response_file,
    references,
    *,
    layouts_dir=None,
    processes: int = 1,
) -> list[dict]:
    """Grade every benchmark question of one (task, cohort, model) run.

    `references` are the rows of references/<task>/<cohort>.csv as dicts.
    Returns one row per benchmark question, including questions without a
    retained response (graded wrong). Path collision validity is computed
    only when `layouts_dir` is given.
    """
    responses = load_responses(response_file)
    with_path_validity = layouts_dir is not None and task == "shortest_path"
    questions = [
        (ref, *_question_row(int(ref["layout_id"]), responses, ref["answer"])) for ref in references
    ]
    jobs = [
        (
            task,
            ref,
            record["text"],
            layout_path(layouts_dir, cohort, row["layout_id"]) if with_path_validity else None,
        )
        for ref, row, record in questions
        if record is not None
    ]
    graded = iter(_grade_jobs(jobs, processes))
    for _, row, record in questions:
        row.update(next(graded) if record is not None else _ungraded(task, with_path_validity))
    return [row for _, row, _ in questions]


def table_round(pct: float) -> float:
    """Rounding used for the paper tables: percentages were stored with two
    decimals and printed with one."""
    return round(round(pct, 2), 1)


def summarize(rows: list[dict]) -> dict:
    """Paper table metrics for one (task, cohort, model) run, in percent.

    accuracy_full  = correct / all benchmark questions
    accuracy_valid = correct / questions with a retained response
    dropped_pct    = questions without a retained response / all questions
                     (the appendix "% token-limit stop reason" tables)
    For shortest_path, `grade` is the Fréchet criterion; collision validity is
    added as collision_free_full / collision_free_valid when computed.
    """
    n_all = len(rows)
    valid = [r for r in rows if r["in_valid_denominator"]]
    n_valid = len(valid)

    def pct(count, total):
        return 100 * count / total if total else 0.0

    out = {
        "n_questions": n_all,
        "n_valid": n_valid,
        "accuracy_full": pct(sum(r["grade"] for r in rows), n_all),
        "accuracy_valid": pct(sum(r["grade"] for r in valid), n_valid),
        "dropped_pct": pct(n_all - n_valid, n_all),
    }
    if rows and rows[0]["path_collision_free"] is not None:
        out["collision_free_full"] = pct(sum(r["path_collision_free"] for r in rows), n_all)
        out["collision_free_valid"] = pct(sum(r["path_collision_free"] for r in valid), n_valid)
    return out
