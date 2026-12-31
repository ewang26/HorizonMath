<h1 align="center">HorizonMath</h1>

<h3 align="center">Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2603.15617"><img src="https://img.shields.io/badge/arXiv-2603.15617-b31b1b.svg" alt="arXiv"></a>
  <a href="https://ewang26.github.io/HorizonMath/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/squashenthus/HorizonMath"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Earlier%20101%20problems-yellow.svg" alt="Earlier 101-problem dataset"></a>
</p>

<p align="center">
  <b>Accepted to ICLR 2027</b>
</p>

<p align="center">
  Erik Y. Wang*, Sumeet R. Motwani*, Eliot Hodges, Dulhan Jayalath, Charles London, Kalyan Ramakrishnan,<br>
  Jakob Foerster, Cheng Zhang, Flaviu Cipcigan, Philip Torr, Alessandro Abate
</p>

<p align="center">
  Stanford University · Benchmark · University of Oxford · Princeton University · Ellison Institute of Technology
</p>

<p align="center">
  *Joint first authors. Correspondence: <a href="mailto:erikwang@stanford.edu">erikwang@stanford.edu</a>, <a href="mailto:sumeet.motwani@eng.ox.ac.uk">sumeet.motwani@eng.ox.ac.uk</a>
</p>

HorizonMath is an evaluation of frontier reasoning models on predominantly unsolved mathematical research problems. It includes automatic verifiers for checking proposed answers without requiring formal verification such as Lean.

## Run with Harbor

[Harbor](HARBOR.md) is the default evaluator. Install Python 3.12 and uv, then start Docker with Compose v2. The first image build needs internet access. Try a known construction without any API keys.

```bash
uv sync --locked
uv run scripts/export_harbor.py --dataset expanded
uv run harbor run -p harbor-tasks/expanded -a oracle -i sum_three_cubes_primitive_192
```

Expect a reward of 1. The [Harbor guide](HARBOR.md) covers standard agents, direct provider calls, saved responses, regrading and reporting. Harbor builds SageMath into the images for tasks that need it.

Put API keys in a project-local `.env` file. Default runs use `OPENROUTER_API_KEY` for generation and `GEMINI_API_KEY` for reviewing numerically correct answers. For direct generation, set the key for the selected provider (`OPENAI_API_KEY`, `GEMINI_API_KEY` or `ANTHROPIC_API_KEY`). Prompt previews and local validators need no keys.

Use an isolated Docker host for untrusted submissions. The task images have network access by default.

## Problem Taxonomy

Use `--dataset expanded` or `--dataset 161` to run **161 problems**. This includes the original 113, the [first 18 additions](data/problems_extended_additions.json) and [30 more problems](data/problems_expanded_additions.json). Of the 30, 17 require a construction and 13 require a strict improvement over a reference result.

The default `original` set (`113`, `default`) and the `extended` set (`131`, `v2`) retain their membership and order. The counts below describe the original 113 in `data/problems_full.json`.

- **`domain`** (problem area): number_theory (20), special_functions (19), statistical_mechanics (15), discrete_geometry (15), combinatorics (13), spectral_theory (12), continuum_physics (10), coding_theory (9)
- **`solvability`** (difficulty level): 0 (calibration, 16), 1 (likely solvable, 25), 2 (challenging, 64), 3 (possibly unsolvable, 8)
- **`output_type`** (artifact type): constant (56), function (15), formula_discovery (3), construction (39)
- **`evaluation_mode`** (how answers are checked): ground_truth_computable (71), benchmark_best_known (32), new_construction (10)

Solvability 0 problems have known solutions and serve as a verification step for the evaluation pipeline and a calibration for models.

### Pass criteria

- `ground_truth_computable`: matches the reference value to 20 significant digits and passes the compliance check. For references with fewer than 20 digits, all but the last must match. Functions must match at every test point.
- `benchmark_best_known`: valid and strictly better than the published baseline. Ties and missing baselines receive no credit.
- `new_construction`: satisfies every condition checked by the validator.

## Running the Benchmark

Preview a prompt without API calls, then generate one answer and grade it with Harbor.

```bash
uv run scripts/run_benchmark.py --problem diff_basis_upper --debug
uv run scripts/run_benchmark.py --problem diff_basis_upper --evaluate
```

Run `uv run scripts/run_benchmark.py` to generate responses for the **original 113 problems** and save them for later evaluation. The defaults are one request at a time, high reasoning effort and tools off. Use `--problem` with exact IDs separated by commas or `--range 0-9` for the first ten problems.

| Provider | Default model | Optional tools with `--tools` |
| --- | --- | --- |
| `openrouter` (default) | `openai/gpt-6.2-sol` | None |
| `openai` | `gpt-6.2-sol` | Web search |
| `gemini` | `gemini-4-carbon` | Search and code execution |
| `anthropic` | `claude-opus-4-6` | None |

Use `--provider` and `--model` to select a model. Set `--reasoning-effort` to a level the model supports. Gemini uses `xhigh` for `gemini-4-neon` and `high` for Carbon.

```bash
# Generate and evaluate all 161 problems with five concurrent generation requests
uv run scripts/run_benchmark.py --dataset expanded --parallel 5 --evaluate

# Resume an interrupted run using its printed directory
uv run scripts/run_benchmark.py --resume results/my_run --evaluate

# Score previously generated responses
uv run scripts/evaluate_responses.py results/my_run

# Combine evaluated, non-overlapping selections from the same configuration
uv run scripts/aggregate_results.py results/part1 results/part2 -o results/combined
```

Each run saves settings and problem IDs in `config.json`, prompts in `prompts.jsonl` and answers in `responses.jsonl`. Resume retries missing or empty answers. For older runs, resume can recover the attempted IDs from a completed evaluation. If the selection is unknown, repeat the original selection or specify `--all`.

Both `--evaluate` and `evaluate_responses.py` validate the saved selection, export those tasks and replay the answers through Harbor. They write `evaluation.jsonl` and `summary.json` in the run directory and keep the tasks and job under `harbor/run-*/`. If grading fails, fix the problem and rerun `evaluate_responses.py` without paying for generation again. Use `--force` to replace existing scores. [Numeric review](#numeric-review) can incur charges on each evaluation.

For a detached run, `./scripts/tmux_run.sh` generates and evaluates with five parallel generation requests by default. It accepts the same selection flags. Use `--phase generate` for generation only or `--phase evaluate --resume results/my_run` to score saved answers.

### Standalone evaluation

For trusted submissions, add `--local` to `run_benchmark.py --evaluate` or `evaluate_responses.py` to run the standalone evaluator without Docker. This executes submitted Python in a subprocess on your machine with access to files and the network. Some local validators require [SageMath](https://doc.sagemath.org/html/en/installation/index.html). If Sage is outside your PATH, set `SAGE_CMD=/path/to/sage`.

### Numeric review

Numerically correct answers need a strict majority of five votes for a genuine closed form. The default reviewer is Gemini 4 Neon with `xhigh` thinking. Failed calls and invalid responses count as indeterminate votes. Without a majority the result is indeterminate and receives no credit.

To use GPT-5.6 Terra for review, set `OPENAI_API_KEY` and the following in `.env`.

```bash
COMPLIANCE_PROVIDER=openai
COMPLIANCE_MODEL=gpt-5.6-terra
COMPLIANCE_REASONING_EFFORT=high
```

## Evaluating Individual Solutions

`scripts/evaluate.py` checks a single solution locally. It selects the mode from the problem's `evaluation_mode` and skips the LLM review. Use `evaluate_responses.py` for a full benchmark score.

- **Numeric** (`ground_truth_computable`): compares returned digits against the ground truth.
- **Benchmark** (`benchmark_best_known`): validates the construction and compares metrics against baselines.
- **Construction** (`new_construction`): validates the construction (pass/fail, no baseline comparison).

```bash
uv run python scripts/evaluate.py --llm-output solution.txt --problem-id w4_watson_integral
uv run python scripts/evaluate.py --llm-output solution.txt --problem-id diff_basis_upper --json
uv run python scripts/evaluate.py --list-problems --mode benchmark
uv run python scripts/evaluate.py --list-problems --dataset extended
```

### LLM Output Format

LLMs should output a `proposed_solution()` function:

```python
# A constant: return a number
def proposed_solution():
    from mpmath import mp
    return mp.pi**2 / 6

# A function: take the parameters named in the prompt and return a number
def proposed_solution(n, x):
    ...

# Benchmark and construction problems: return a dict or list that can be converted to JSON
def proposed_solution():
    return {"n": 9, "basis": [0, 1, 2, 6, 9]}
```

Each validator documents its expected input format in its docstring.

## Contributing Problems

We welcome new problem contributions! To propose a problem, open a GitHub issue with the following:

1. **Problem description** — a clear mathematical statement, including the source (paper, Math Stack Exchange, etc.)
2. **Classification** — the proposed `output_type`, `domain`, `evaluation_mode`, and `solvability` level (see [Problem Taxonomy](#problem-taxonomy))
3. **Full implementation** — depending on the evaluation mode, include:

| Evaluation Mode | What to provide |
|---|---|
| `ground_truth_computable` | A numerics script that computes the answer to at least 50 digits of precision, or a reliable academic source providing a pre-computed numerical value |
| `benchmark_best_known` | A validator script **and** a baseline value with source citation |
| `new_construction` | A validator script |

If you include a script, please explain the method it uses and why it's correct.

### Numerics scripts

A numerics script computes the ground-truth value to high precision. It should be a standalone Python file:

```python
from mpmath import mp

def compute():
    with mp.workdps(110):
        return mp.pi**2 / 6

if __name__ == "__main__":
    print(mp.nstr(compute(), 100))
```

### Validators

A validator checks whether a proposed construction is mathematically valid and returns metrics. It should export a single `validate(solution)` function:

```python
from . import ValidationResult, parse_integer, success, failure

def validate(solution) -> ValidationResult:
    """
    Expected input format:
        {"n": <int>, "basis": [b0, b1, b2, ...]}
    """
    # 1. Parse the input
    try:
        n = parse_integer(solution["n"])
        basis = {parse_integer(b) for b in solution["basis"]}
    except (KeyError, TypeError, ValueError) as e:
        return failure(f"Could not parse solution: {e}")
    if n < 1:
        return failure("n must be positive")

    # 2. Check that every k in {1, ..., n} is a difference of two basis elements
    differences = {a - b for a in basis for b in basis}
    missing = [k for k in range(1, n + 1) if k not in differences]
    if missing:
        return failure(f"{len(missing)} differences are missing", basis_size=len(basis))

    # 3. Return the metrics
    return success(
        f"Valid basis of size {len(basis)}",
        n=n,
        basis_size=len(basis),
        ratio=len(basis)**2 / n,
    )
```

- `success(message, **metrics)` and `failure(message, **metrics)` are the only return types needed.
- Document the expected input format in the docstring.
- For benchmark problems, return **metrics** as keyword arguments — one of these is compared against the baseline.
- Helper utilities available from the `validators` package: `parse_integer`, `parse_rational`, `load_solution`, `run_sage_script`.

### Baselines (benchmark problems only)

For `benchmark_best_known` problems, provide a baseline entry for `data/baselines.json`:

```json
{
  "problem_id": "diff_basis_upper",
  "baseline": {
    "value": "129600/49109",
    "direction": "minimize",
    "metric": "Upper bound on the infimum of Δ(n)²/n over positive integers n",
    "metric_key": "ratio",
    "source": {
      "title": "Mathematical exploration and discovery at scale",
      "authors": ["Bogdan Georgiev", "Javier Gómez-Serrano", "Terence Tao", "Adam Zsolt Wagner"],
      "year": 2025,
      "url": "https://arxiv.org/abs/2511.02864v3"
    }
  }
}
```

- `direction`: `"minimize"` or `"maximize"` — whether lower or higher values are better.
- `metric_key`: which key from the validator's returned metrics to compare against the baseline.
- Include a source citation for the baseline value.

## Citation

```bibtex
@inproceedings{wang2026horizonmath,
  title     = {Measuring Progress in Reasoning Toward Mathematical
               Discovery with Automatic Verification},
  author    = {Wang, Erik Y. and Motwani, Sumeet R. and Hodges, Eliot and
               Jayalath, Dulhan and London, Charles and
               Ramakrishnan, Kalyan and Foerster, Jakob and
               Zhang, Cheng and Cipcigan, Flaviu and
               Torr, Philip and Abate, Alessandro},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {To appear}
}
```
