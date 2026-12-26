<h1 align="center">HorizonMath</h1>

<h3 align="center">Measuring AI Progress Toward Mathematical Discovery with Automatic Verification</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2603.15617"><img src="https://img.shields.io/badge/arXiv-2603.15617-b31b1b.svg" alt="arXiv"></a>
  <a href="https://ewang26.github.io/HorizonMath/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/squashenthus/HorizonMath"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-yellow.svg" alt="Dataset"></a>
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

## Setup

```bash
uv sync
```

Some validators require [SageMath](https://www.sagemath.org/). Install it separately (see the [installation guide](https://doc.sagemath.org/html/en/installation/index.html)). If Sage is not on your PATH, set `SAGE_CMD=/path/to/sage`.

Create a `.env` file with your API keys. You only need keys for the providers you use: `OPENROUTER_API_KEY` (default provider), `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (also used by the compliance check).

## Problem Taxonomy

The default benchmark contains **113 problems** across 8 domains, classified by four fields in `data/problems_full.json`. An extended **131-problem** set is also available: the original 113 plus 18 additional problems stored in `data/problems_extended_additions.json`. Select it with `--dataset extended` (aliases: `131`, `v2`). The default remains `--dataset original` (aliases: `113`, `default`).

- **`domain`** (problem area): number_theory (20), special_functions (19), statistical_mechanics (15), discrete_geometry (15), combinatorics (13), spectral_theory (12), continuum_physics (10), coding_theory (9)
- **`solvability`** (difficulty level): 0 (calibration, 10), 1 (likely solvable, 29), 2 (challenging, 66), 3 (possibly unsolvable, 8)
- **`output_type`** (artifact type): constant (56), function (15), formula_discovery (3), construction (39)
- **`evaluation_mode`** (how answers are checked): ground_truth_computable (71), benchmark_best_known (33), new_construction (9)

Solvability 0 problems have known solutions and serve as a verification step for the evaluation pipeline and a calibration for models.

### Pass criteria

- `ground_truth_computable`: matches the reference value to 20 significant digits and passes the compliance check. For references with fewer than 20 digits, all but the last must match. Functions must match at every test point.
- `benchmark_best_known`: valid and strictly better than the published baseline.
- `new_construction`: satisfies every condition checked by the validator.

## Running the Benchmark

The benchmark has a two-phase pipeline:

1. **Phase 1 — Generate responses** (`run_benchmark.py`): Prompts models and saves raw responses to `responses.jsonl`.
2. **Phase 2 — Evaluate responses** (`evaluate_responses.py`): Evaluates saved responses against ground truths, validators, and baselines.

Responses can be re-evaluated without querying the model again, and interrupted runs can be continued with `--resume`.

### Running with tmux (recommended)

The `tmux_run.sh` wrapper runs both phases in a detached tmux session, so benchmark runs survive SSH disconnects. Output is logged to `results/tmux_run_<timestamp>.log`.

```bash
# Full benchmark with defaults (OpenRouter gpt-5.2, 5 parallel)
./scripts/tmux_run.sh

# Specify provider and model
./scripts/tmux_run.sh --provider openai --model gpt-5.2-pro

# GPT-5.6 Sol with max reasoning
./scripts/tmux_run.sh --provider openai --model gpt-5.6-sol --reasoning-effort max

# Gemini 4 (choose one model per run)
./scripts/tmux_run.sh --provider gemini --model gemini-4-neon
./scripts/tmux_run.sh --provider gemini --model gemini-4-carbon

# Single problem
./scripts/tmux_run.sh --problem diff_basis_upper

# Resume an interrupted run
./scripts/tmux_run.sh --resume results/openrouter_openai-gpt-5.2_20260205_143022/

# Run only generation or evaluation
./scripts/tmux_run.sh --phase generate --provider openai --model gpt-5.2
./scripts/tmux_run.sh --phase evaluate --resume results/openrouter_openai-gpt-5.2_20260205_143022/
```

```bash
tmux attach -t openmath       # Attach to see live output
# Ctrl-b d                    # Detach without stopping
tmux kill-session -t openmath # Abort the run
```

### Running each phase manually

**Phase 1 — Generate responses:**

```bash
uv run scripts/run_benchmark.py                                    # Full benchmark (OpenRouter gpt-5.2)
uv run scripts/run_benchmark.py --provider openai --model gpt-5.2-pro  # Use OpenAI directly
uv run scripts/run_benchmark.py --provider openai --model gpt-5.6-sol --reasoning-effort max
uv run scripts/run_benchmark.py --provider gemini --model gemini-4-neon
uv run scripts/run_benchmark.py --provider gemini --model gemini-4-carbon
uv run scripts/run_benchmark.py --problem w4_watson_integral       # Single problem
uv run scripts/run_benchmark.py --parallel 10                      # Parallel generation
uv run scripts/run_benchmark.py --resume results/<run_dir>/        # Reuse the saved provider and model
uv run scripts/run_benchmark.py --dataset extended                 # Original 113 plus 18 additional problems
```

OpenAI GPT-5.6 models available to the runner are `gpt-5.6-sol`,
`gpt-5.6-terra`, and `gpt-5.6-luna`. For OpenAI and OpenRouter requests,
`--reasoning-effort` accepts `none`, `low`, `medium`, `high`, `xhigh`, or `max`.
The default remains `high` for compatibility with existing benchmark runs.

For `--provider gemini`, the runner uses `xhigh` for `gemini-4-neon` and
`high` for `gemini-4-carbon`. Both request up to 1,048,576 tokens, shared
with the prompt. The SDK automatically continues long responses.

**Phase 2 — Evaluate responses:**

```bash
uv run scripts/evaluate_responses.py results/<run_dir>/            # Evaluate all responses
uv run scripts/evaluate_responses.py results/<run_dir>/ --force    # Re-evaluate from scratch
uv run scripts/evaluate_responses.py results/<run_dir>/ --dataset extended
```

If any API calls failed in Phase 1, Phase 2 must be run with `--force`, since
`evaluation.jsonl` already exists.

Numerically correct answers to `ground_truth_computable` problems are also
reviewed by an LLM, which rejects solutions that are not genuine closed forms
(e.g., numerical integration, truncated series, or hardcoded values). The
verdict is a strict majority of five votes. The default reviewer is Gemini 4
Neon with `xhigh` thinking.
To use GPT-5.6 Terra with high reasoning instead, set these values in the
project-local `.env` file:

```bash
COMPLIANCE_PROVIDER=openai
COMPLIANCE_MODEL=gpt-5.6-terra
COMPLIANCE_REASONING_EFFORT=high
```

The selected provider requires its corresponding API key. Failed calls and
invalid responses count as indeterminate votes. Without a majority, the answer
is recorded as `indeterminate` and does not pass.

### Output Structure

Results are saved to timestamped folders in `results/`:

```
results/openai_gpt-5.2_20260205_143022/
├── config.json          # Run configuration
├── prompts.jsonl        # Problem prompts (saved before API calls)
├── responses.jsonl      # Raw LLM responses (Phase 1 output)
├── evaluation.jsonl     # Per-problem evaluation results (Phase 2 output)
└── summary.json         # Detailed statistics
```

Both scripts support additional options — run with `--help` for full details.

### Aggregating split runs

You can split a benchmark across parallel jobs using `--range` (0-based inclusive indices):

```bash
uv run scripts/run_benchmark.py --range 0-49 --provider openai --model gpt-5.2-pro
uv run scripts/run_benchmark.py --range 50-112 --provider openai --model gpt-5.2-pro
```

Evaluate each run with `evaluate_responses.py`, then merge the results:

```bash
uv run scripts/aggregate_results.py results/openai_gpt-5.2-pro_*/ -o results/gpt-5.2-pro_combined/
```

## Evaluating Individual Solutions

The evaluation script (`scripts/evaluate.py`) can evaluate a single LLM solution file. The mode is auto-detected from the problem's `evaluation_mode`:

- **Numeric** (`ground_truth_computable`): compares returned digits against the ground truth.
- **Benchmark** (`benchmark_best_known`): validates the construction and compares metrics against baselines.
- **Construction** (`new_construction`): validates the construction (pass/fail, no baseline comparison).

```bash
uv run python scripts/evaluate.py --llm-output solution.txt --problem-index 34
uv run python scripts/evaluate.py --llm-output solution.txt --problem-id diff_basis_upper --json
uv run python scripts/evaluate.py --list-problems --mode benchmark
uv run python scripts/evaluate.py --list-problems --dataset extended
```

### Reading benchmark comparisons

A benchmark pass means the submission improved the fixed target in the prompt. It does not establish a research record. For example, a valid 604-point configuration in dimension 11 beats the original 593-point target and ties the [later 604-point construction](https://arxiv.org/abs/2606.10402).

The December 2026 revision adds a second comparison for six tasks. In JSON, `baseline_comparison.result` controls the benchmark score. The optional `baseline_comparison.later_reference` gives the newer value, date, source and verdict. Both comparisons use the same metric, direction and relative tolerance. These are dated snapshots. Public certificates remain excluded from discovery credit.

| Task | Fixed target | Later reference |
| --- | ---: | ---: |
| Kissing number, dimension 11 | 593 | [604](https://arxiv.org/abs/2606.10402) |
| Elliptic curve rank lower bound | 29 | [32](https://dujella.github.io/tors/rankhist.html) |
| Diagonal Ramsey upper bound | 3.7992 | [3.69507](https://arxiv.org/abs/2609.14525) |
| Thin triangles, 128 slopes | 0.1148103258186177 | [0.10673456419616238](https://einsteinarena.com/api/solutions/2816) |
| Nonnegative autocorrelation | 1.5028503020710076 | [1.5026681854204647](https://einsteinarena.com/api/solutions/3952) |
| Signed autocorrelation | 1.4545548626983325 | [1.4483102067319116](https://einsteinarena.com/api/solutions/3948) |

The last three values come from replaying public constructions. Their `data_sha256` fields in [baselines.json](data/baselines.json) hash the EinsteinArena submission's `data` object serialized with Python's `json.dumps(data, sort_keys=True, separators=(',', ':')).encode()`. The final digits may vary by platform.

**Scoring corrections**

- Finite-field Kakeya compares the set size with [(2p³ + 7p² − 1)/8](https://dualverse.ai/station/math/finite-field-kakeya/) at the submitted prime p ≡ 1 mod 4. The previous density target of 0.2107 was below the [proven lower bound of 1/4](https://arxiv.org/abs/2108.00074).
- Merit factor uses [the length-191 reference](https://doi.org/10.1109/ACCESS.2018.2789916) at full precision, 36481/3806, for all lengths of at least 100. The rounded value 9.5851 credited a tie as a win.
- Dimension 9 compares point counts with 306. Difference bases and parametric spherical codes count test cases beating their individual targets. All cases must be valid and at least one must improve.
- The Ramsey validator checks both orientations of the [published rate bound](https://arxiv.org/abs/2407.19026v2). The original 3.6961 witness fails this check. The later independent proof uses a different argument.
- Thin-triangle area uses rational arithmetic on the submitted intercepts to avoid loss of width under large translations.

For historical comparisons, use the original evaluation commit. For revised scores, revalidate the raw submissions. Missing or non-finite required metrics return `invalid_metric` and cannot earn a pass.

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
mp.dps = 110  # at least 100 digits of precision

def compute():
    # Your computation here
    return result

if __name__ == "__main__":
    print(str(compute()))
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
    "value": "2.6390",
    "direction": "minimize",
    "metric": "Upper bound on the limit constant C = lim Delta(n)^2/n for difference bases",
    "metric_key": "ratio",
    "source": {
      "title": "Mathematical exploration and discovery at scale",
      "authors": ["Bogdan Georgiev", "Javier Gómez-Serrano", "Terence Tao", "Adam Zsolt Wagner"],
      "year": 2025,
      "url": "https://arxiv.org/abs/2511.02864"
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
