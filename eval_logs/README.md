# FloorplanQA evaluation logs

Per-question logs of the **JSON-only evaluation** reported in the ICML 2026 paper:
15 models × 8 tasks × 4 room sets. This is the input condition of the main results and of the appendix tables
*Question-level accuracy on full dataset* / *on completed answers* and *% token-limit stop reason*.
The main-paper results do not use tools: every run in this release uses the JSON-only input with tools **off**.
The paper's separate tool-augmentation experiment (GPT-4.1 / GPT-4.1-mini with a Python interpreter) and the
image-input runs (Boxes, Icons, GenImg) are not included in this release.

| | |
|---|---|
| Questions per task and model | 2,000 (kitchens 600, living rooms 600, bedrooms 600, HSSD 200) |
| Graded rows | 240,000 (one per question × model) |
| Raw provider records | 480 files (task × room set × model), unmodified |
| Scorer | `scorer/floorplanqa_scorer.py`, version 1.0 = the scorer used for the paper |

## Download

The data files are stored with [Git LFS](https://git-lfs.com). A normal clone fetches the code, the graded
tables (`graded/`, 17 MB) and the small CSVs. Raw responses (~370 MB) and prompts (~5 MB) are fetched on request:

```bash
git lfs install
git clone https://github.com/OldDeLorean/FloorplanQA.git && cd FloorplanQA
# --exclude="" overrides the default exclusion of responses/ and prompts/ (see .lfsconfig)
git lfs pull --exclude="" --include="eval_logs/responses/json_only/max_box/**,eval_logs/responses/json_only/repositioning/**"
git lfs pull --exclude="" --include="eval_logs/**"                   # everything (~390 MB)
```

Layouts are the Hugging Face release
[OldDelorean/FloorplanQA-Layouts](https://huggingface.co/datasets/OldDelorean/FloorplanQA-Layouts) (commit `9ffb74c`).
They are byte-identical to the layouts used in the evaluation; `layouts_sha256.csv` lists every file's SHA-256.

## Contents

| Path | What |
|---|---|
| `runs.csv` | One row per model: model ID as sent, provider and API, `max_tokens`, temperature, reasoning settings, tools, provider-reported model, run dates, counts of missing / truncated / errored responses |
| `graded/json_only/<task>.csv.gz` | One row per question × model (fields below) |
| `responses/json_only/<task>/<cohort>/<model>_<max_tokens>.jsonl.gz` | Raw provider batch output, byte-for-byte (gzip only), including reasoning traces where the provider returned them |
| `prompts/json_only/<task>/<cohort>.jsonl.gz` | Exact system + user messages, stored once per question (`prompt_id`, `question_id`, `messages`). All 15 models received the same messages |
| `references/<task>/<cohort>.csv` | Benchmark questions and reference answers (`answer` column) |
| `layouts_sha256.csv` | SHA-256 of every layout file |
| `published_tables/main_tables.csv` | Every cell of the six appendix tables, as printed in the paper |
| `published_tables/main_check.csv` | Those cells recomputed from the raw responses by `reproduce_tables.py` |
| `scorer/` | `floorplanqa_scorer.py` (parsing, grading, denominators) and `reproduce_tables.py` |
| `MANIFEST.sha256` | Checksums of all files in this folder |

Cohorts: `kitchens`, `living_rooms`, `bedrooms`, `hssd_data_simplified` (HSSD). Model files and settings: `runs.csv`.

### Graded table fields

| Field | Meaning |
|---|---|
| `question_id` | `<task>/<cohort>/<layout_id>`; one question per layout per task |
| `layout_file`, `layout_sha256` | Layout in the HF release and its checksum |
| `prompt_id` | Key into `prompts/`; first 16 hex digits of the SHA-256 of the messages |
| `condition`, `tools_enabled` | `json_only`, `False` |
| `model`, `reported_model`, `provider`, `max_tokens` | Model ID as sent; model the API reported (if it reported one) |
| `response_file`, `record_line` | Raw record used for grading (0-based line number in the file) |
| `n_records` | Records for this question in the file (normally 1) |
| `failure` | `none`, `length` (output-token limit), `no_content` (empty answer), `api_error`, `missing` (no record) |
| `finish_reason` | As returned by the provider |
| `in_valid_denominator` | Whether the question counts in the "completed answers" accuracy |
| `parsed_prediction`, `parse_status` | Parsed answer (JSON); `parsed`, `no_match`, or `not_scored` (no usable response) |
| `reference` | Reference answer |
| `grade` | Published grade. For Shortest Path: the Fréchet criterion |
| `grade_relative_only` | Numeric tasks only: the strictly relative alternative below |
| `frechet_distance`, `path_collision_free` | Shortest Path only |
| `scorer` | Scorer version (`1.0`) |

## How answers are graded

The text after the last `</think>` is searched for the final answer (regexes in `floorplanqa_scorer.py`).

| Task | Parsed answer | Correct if |
|---|---|---|
| Pair Distance, View Angle, Max Box, Repositioning | number after `Final answer:` (or `\boxed{}`) | `numpy.isclose(reference, prediction, rtol=0.02, atol=0.02)` |
| Free Space | same | same with `0.05` |
| Visibility (`obstruction`) | list after `Final answer:` | same set of object labels |
| Placement | text after `Final answer:` | lowercased answer is `true` exactly when the reference is True |
| Shortest Path | list of `(x, y)` points | Fréchet distance to the reference path < 0.6 m (`grade`); collision-free at 0.1 m clearance (`path_collision_free`) |

`numpy.isclose(a, b, rtol=t, atol=t)` accepts `|reference − prediction| ≤ t + t·|prediction|`. Besides the relative
tolerance described in the paper, this also accepts differences of up to `t` units (0.02 m, m² or degrees;
0.05 m² for Free Space), e.g. 0.10 m for a reference of 0.09 m. `grade_relative_only` gives the strictly relative
version, `|reference − prediction| ≤ t·|reference|`. Averaged over the four room sets, the model order is the
same under both for View Angle, Free Space and Repositioning; in Pair Distance (4 pairs) and Max Box (1 pair),
models less than 2 points apart swap places.

Answers that cannot be parsed are wrong, with one exception: in Placement, any answer other than `true`
(including an unparseable one) counts as `false`, so it is graded correct when the reference is False
(57 of 26,554 completed Placement answers). Collision validity requires the layouts and the pathfinder in
`src/qa_generation/shortest_path/`.

### Denominators and attempts

- **Full accuracy** = correct / all questions (600 or 200). Missing, truncated and unparseable answers are wrong.
- **Accuracy on completed answers** = correct / questions with a usable response. Excluded: no record,
  `length` / `MAX_TOKENS` stops, and provider errors without content. Unparseable answers stay in.
  Claude responses that stopped at `max_tokens` were not excluded.
- **"% token-limit stop reason"** in the appendix = questions excluded above / all questions. Besides token-limit
  stops it includes missing batch results and provider errors; `failure` gives the reason for each question.
- **Attempts**: one response file per task, room set and model, with one request per question. Failed requests were not
  merged back from retries. If a question has several records in a file, the last usable one is graded; this
  happens only in `view_angle/living_rooms/gpt-oss-120b_12288.jsonl` (every question twice; `n_records = 2`).

## Reproduce the tables

```bash
pip install numpy pandas shapely
git lfs pull --exclude="" --include="eval_logs/responses/json_only/**"
# layouts: download OldDelorean/FloorplanQA-Layouts and pass its layouts/ folder
python eval_logs/scorer/reproduce_tables.py --layouts /path/to/FloorplanQA-Layouts/layouts
python eval_logs/scorer/reproduce_tables.py --tasks max_box repositioning     # faster subset, no layouts needed
```

Paper tables show percentages rounded to two decimals and then to one (`table_round`).

### Result

Recomputing from the raw responses (`published_tables/main_check.csv`) gives **1,547 / 1,560** printed cells:

| Table | Cells reproduced |
|---|---|
| Accuracy on full dataset (standard + reasoning models) | 539 / 540 |
| Accuracy on completed answers (standard + reasoning models) | 540 / 540 |
| % token-limit stop reason (standard + reasoning models) | 468 / 480 |

The 13 cells that differ:

- **gpt-oss-120b, Pair Distance, kitchens (full accuracy):** the paper shows 99.3, which is that model's
  living-room value. The logs give **98.0**. This is a transcription error in the table.
- **12 drop-rate cells** (Max Box, View Angle and Shortest Path for some standard models; Free Space, living rooms, for
  DeepSeek-R1): differences of 0.2–2.8 points. The accuracy-on-completed-answers table for the same cells
  agrees with the logs. The per-question `failure` column shows what was dropped in each case.

## License

The logs (everything in `eval_logs/` except `scorer/`) are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (see [`LICENSE-DATA`](../LICENSE-DATA)).
The scorer is under the MIT + NO CLAUDE License (MITNC-1.0, see [`LICENSE`](../LICENSE)), like the rest of the code.
