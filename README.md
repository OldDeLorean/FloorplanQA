<div align="center">

# FloorplanQA: A Benchmark for Spatial Reasoning in LLMs using Structured Representations

<img src="docs/assets/logo-icml.svg" alt="ICML 2026" height="32">

**ICML 2026** · Seoul, South Korea

</div>
<hr style="margin-top: 0; margin-bottom: 8px;">
<div align="center">
  <a href="https://olddelorean.github.io/FloorplanQA/"><img alt="Project Page" src="https://img.shields.io/badge/🌐%20Project-FloorplanQA-42a5f5"></a>
  <a href="https://proceedings.mlr.press/v306/rodionov26a.html"><img alt="ICML 2026 (PMLR)" src="https://img.shields.io/badge/ICML%202026-PMLR%20v306-6a1b9a"></a>
  <a href="https://arxiv.org/abs/2507.07644"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2507.07644-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/OldDelorean/FloorplanQA-Layouts"><img alt="HF Layouts" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Layouts-ffc107"></a>
  <a href="eval_logs/"><img alt="Evaluation Logs" src="https://img.shields.io/badge/📊%20Eval%20Logs-per--question-2e7d32"></a>
  <a href="LICENSE"><img alt="Code License: MIT + NO CLAUDE" src="https://img.shields.io/badge/Code-MITNC--1.0-green"></a>
  <a href="LICENSE-DATA"><img alt="Data License: CC BY-NC 4.0" src="https://img.shields.io/badge/Data-CC%20BY--NC%204.0-lightgrey"></a>
</div>

<div align="center">

[Fedor Rodionov](https://olddelorean.github.io/)<sup>1</sup>, [Abdelrahman Eldesokey](https://abdo-eldesokey.github.io/)<sup>1</sup>, [Michael Birsak](https://birsakm.github.io/)<sup>1</sup>, [John Femiani](https://jfemiani.github.io/)<sup>2</sup>, [Bernard Ghanem](https://www.bernardghanem.com/)<sup>1</sup>, [Peter Wonka](http://www.peterwonka.net/)<sup>1</sup>

<sup>1</sup>**[KAUST](https://www.kaust.edu.sa/)** &nbsp;&nbsp; <sup>2</sup>**[Miami University](https://miamioh.edu/)**

<img src="docs/assets/logo-kaust.png" alt="KAUST" height="40"> &nbsp;&nbsp;&nbsp; <img src="docs/assets/logo-miami.png" alt="Miami University" height="36">

</div>

<div align="center">

| Boxes (JSON render) | Icons | AI-generated top-down |
| :---: | :---: | :---: |
| <img src="figures/room_0_simple_boxes.png" height="260"> | <img src="docs/assets/render-icons.png" height="260"> | <img src="figures/room_0_nanobana.png" height="260"> |

<p>TL;DR: FloorplanQA asks LLMs eight families of geometric questions (distance, view angle, free space, max box, placement, visibility, repositioning, shortest path) over structured JSON floorplans, and shows that models answering shallow queries often fail to respect physical constraints.</p>
</div>

Code release for **FloorplanQA**, a benchmark of spatial-reasoning questions over
top-down floorplan layouts. The repository contains the layout-rendering
pipelines, the question-generation code for the eight task families, the
prompt-building code used to evaluate LLMs and VLMs, and example layouts to
verify the pipeline end-to-end.

> Layouts are released on Hugging Face: [OldDelorean/FloorplanQA-Layouts](https://huggingface.co/datasets/OldDelorean/FloorplanQA-Layouts).
> Per-question evaluation logs (prompts, raw model responses, parsed answers, references, grades)
> and the scorer that produced the paper's tables are in [`eval_logs/`](eval_logs/).
> This repository contains the **code** plus example layouts.

## Examples

<table>
  <tr>
    <th>Shortest Path: a typical failure</th>
    <th>Placement</th>
  </tr>
  <tr>
    <td><img src="docs/assets/fail-shortest-path.png" height="280" alt="Shortest path failure"></td>
    <td><img src="docs/assets/task-placement.png" height="280" alt="Placement question"></td>
  </tr>
  <tr>
    <td>Ground-truth path (purple) vs. gpt-oss-120B's answer (red), which cuts through an armchair. 14 of 15 models fail this question.</td>
    <td>Can a 2.5 × 1.0 m antique storage chest be placed without overlapping walls or furniture?</td>
  </tr>
</table>

## What's here

```
src/
  rendering/           Top-down rendering of layout JSON
  image_gen/           AI-generated photorealistic top-down images
    generate_nanobana.py        Gemini 3.1 Flash Image (Nano Banana 2) i2i
    prompts.py                  T2I / I2I prompt builders
    preparation_3_0.py          Builds VLM eval batches for image conditions
  qa_generation/       One module per task family
    pair_distance/  free_space/  max_box/  view_angle/
    obstruction/    placement/   repositioning/  shortest_path/
  evaluation/          Prompt assembly for the LLM / VLM evaluation
    preparation.py              JSON-only baseline
    preparation_2_0.py          JSON + image conditions
    preparation_tools.py        Python-Code-Interpreter (tool-augmented)
    questions*.py               Per-condition question/prompt builders
data/examples/         Example layouts (one per generated room type + one HSSD)
scripts/render_examples.py     End-to-end rendering demo
figures/               Example renders of `living_room_0`
```

## Installation

```bash
conda create -n floorplanqa python=3.10
conda activate floorplanqa
pip install -r requirements.txt
```

## Quick start

Render the bundled example layouts:

```bash
python scripts/render_examples.py --out figures/
```

## Question generation

Each module under `src/qa_generation/<task>/` exposes a `generate(layout, ...)`
function returning a list of `(question, answer)` pairs (or, for
`shortest_path`, full valid paths). `utils.py` holds shared geometry helpers.

## Evaluation

`src/evaluation/preparation*.py` assemble the per-model prompt batches:

- `preparation.py` — JSON-only baseline (the strongest condition in the paper).
- `preparation_2_0.py` — JSON + image conditions (Boxes / Icons).
- `preparation_tools.py` — Python Code Interpreter augmentation.
- `src/image_gen/preparation_3_0.py` — VLM batches with AI-generated images.

`questions*.py` build the prompt strings; one variant per input condition.

## Image generation

`src/image_gen/generate_nanobana.py` calls Gemini 3.1 Flash Image in
image-to-image mode to convert each schematic render into a photorealistic
top-down view while keeping furniture positions fixed. Requires
`GOOGLE_API_KEY` to be set.

## License

- **Code** (`src/`, `scripts/`, `eval_logs/scorer/`): MIT + NO CLAUDE License (MITNC-1.0), see [`LICENSE`](LICENSE).
- **Data** (the layouts on Hugging Face, `eval_logs/` except the scorer, `data/examples/`, `figures/`):
  [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)
  (see [`LICENSE-DATA`](LICENSE-DATA)). The HSSD layouts are derived from
  [HSSD](https://huggingface.co/datasets/hssd/hssd-hab), which is itself released under CC BY-NC 4.0.

## Citation

If you use FloorplanQA in your work, please cite:

```bibtex
@inproceedings{rodionov2025floorplanqa,
  title     = {{F}loorplan{QA}: A Benchmark for Spatial Reasoning in {LLM}s
               using Structured Representations},
  author    = {Rodionov, Fedor and Eldesokey, Abdelrahman and Birsak, Michael
               and Femiani, John and Ghanem, Bernard and Wonka, Peter},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {105474--105511},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/rodionov26a.html}
}
```
