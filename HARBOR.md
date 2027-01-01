# HorizonMath with Harbor

Use Harbor for task selection, concurrency, retries, artifact collection and regrading. Each exported directory is a [local Harbor task](https://docs.harborframework.com/tasks/overview) with its own instructions, Python environment definition, verifier, problem data and applicable validator. The scripts in this repository generate the tasks. A standard Harbor agent can run an exported dataset without this checkout.

## Default benchmark workflow

Install the project with `uv sync --locked` and start Docker with Compose v2. Configure provider keys as described in the [README](README.md#run-with-harbor). Use either command below from the project root.

```bash
# Generate a response, then evaluate it in Harbor
uv run scripts/run_benchmark.py --problem diff_basis_upper --evaluate

# Grade a run that already has responses.jsonl
uv run scripts/evaluate_responses.py results/my_run
```

The runner validates the saved responses and exports the selected problems automatically. It runs one Harbor replay trial at a time and preserves the input order in `evaluation.jsonl`. Each invocation keeps its own task export, validated response snapshot and job in `results/<run>/harbor/run-*/`. Use `--force` with the second command to replace existing scores after a successful run. If Harbor fails, prior scores remain in place. To run trusted code on the host instead, append `--local` to either command.

For standard agents, parallel grading or regrading saved artifacts, use the native Harbor commands below.

## Start with two offline calibrations

From the repository root, use Python 3.12, uv and a running Docker engine with Docker Compose v2. The initial image build needs internet access. The two calibrations below require no model credentials.

```bash
uv sync --locked
source .venv/bin/activate
python scripts/export_harbor.py --dataset expanded
harbor lint --select ALL harbor-tasks/expanded/*/
harbor run -p harbor-tasks/expanded -a oracle -n 1 \
  -i sum_three_cubes_primitive_192 -i dts_7_5_min_scope --job-name calibration
python scripts/collect_harbor.py jobs/calibration -o results/calibration
```

Expect two rewards of 1. Running with `-a nop` under a new job name should give two zeros. The numeric calibrations `elliptic_k_moment_3` and `central_binomial_s5` also include solutions and require a configured reviewer to earn credit. Specify an agent explicitly. Most research problems have no known solution and omit the optional oracle.

## Select problems

The exporter defaults to the original 113 problems. It accepts the [same dataset aliases](README.md#problem-taxonomy) as the original runner. Each task keeps the exact problem ID, zero-based dataset index, domain, evaluation mode, output type and solvability in `task.toml`. Harbor can schedule them in any order.

```bash
python scripts/export_harbor.py                          # harbor-tasks/original
python scripts/export_harbor.py --dataset 131            # harbor-tasks/extended
python scripts/export_harbor.py --dataset 161 -o harbor-tasks/subset \
  --problem diff_basis_upper --problem conway_99_graph
```

Repeating an export reuses an identical directory. The exporter refuses to overwrite changed files. After changing data, prompts, validators, evaluator code or dependencies, use `-o` to export to a new directory. To select tasks from an existing export, repeat Harbor's `-i` flag or use a quoted glob. Local selection uses the original directory names, including capitalization. Package names follow the lowercase `horizonmath/<id>` convention.

Use `--data-file` for a custom problem list and `--baselines-file` for benchmark references. Store numeric references as decimal strings in `numeric_value` or as a list of `test_points` with an `args` list and an `expected` string per point. Construction and benchmark IDs need matching modules in `validators/`. Each selected benchmark needs a baseline with a numeric value and a direction of `minimize` or `maximize`.

## Choose an agent

The default uv environment includes Harbor 0.32.0. Keep the virtual environment active for the following commands or prefix each command with `uv run`.

### Standard Harbor agents

Configure the agent's provider key and, for numeric problems, reviewer settings in the project-local `.env`. Use a separate key for evaluation when possible. Only run trusted task packages with access to credentials.

```bash
harbor run -p harbor-tasks/expanded -a terminus-2 -m openai/gpt-5.2 \
  --env-file .env -n 4 --job-name horizon-agent
```

The agent runs as the unprivileged `agent` user and receives the mode instructions and original problem statement. It must save a self-contained Python module defining `proposed_solution` in `/logs/artifacts/solution.py`. The verifier loads the complete module as `solution` and calls the function in a fresh environment. A self-test guarded by `if __name__ == "__main__"` stays inactive.

Files left in the agent's working directory and packages it installs during the trial are unavailable to the verifier. The shared image uses a Python 3.12 base pinned by digest and provides mpmath, NumPy, SciPy, SymPy, NetworkX and fpylll. Four Sage-dependent tasks add Debian's SageMath package and take longer to build.

### Original provider calls inside Harbor

Use the direct agent for comparisons with prior HorizonMath runs. It keeps the original system and user prompts separate and calls `run_single_problem`. A standard agent with shell access measures a different workflow. Keep the agent, model, budget, dataset and reviewer settings with reported scores.

```bash
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
harbor run -p harbor-tasks/expanded -a harbor_adapter.agents:DirectAgent \
  -m openrouter/openai/gpt-6.2-sol --effort high --env-file .env -n 4 --job-name horizon-direct
```

Use `openai/<model>`, `anthropic/<model>`, `gemini/<model>` or `openrouter/<provider>/<model>`. The underlying runner retains its provider-specific reasoning settings and retries. Keep the checkout on `PYTHONPATH` when resuming either custom agent. Direct runs record token usage when returned by the provider.

### Replay an existing responses.jsonl

```bash
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
harbor run -p harbor-tasks/expanded -a harbor_adapter.agents:ReplayAgent \
  --ak "responses=$PWD/results/prior-run/responses.jsonl" \
  --env-file .env -n 4 --job-name horizon-replay
```

Replay sends the saved response text to the same verifier without calling a solver. The file must contain exactly one row per selected problem ID. Use `-i` for a partial run. Missing or ambiguous records raise agent errors. A record with a `null` response counts as an empty answer and scores zero. Both custom agents keep the original record in `agent/response.json` and submit the text via `/logs/artifacts/response.txt` for the original Markdown and Python extraction logic.

## Scoring and credentials

Harbor runs a [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) with fresh files and transferred artifacts. Only the verifier image includes `tests/`. The verifier runs submitted Python as `nobody` with a clean environment and restricts access to the tests and logs. Use an isolated Docker host for untrusted code. The images have network access by default. Keep private credentials out of the task directory, image and submissions.

Each trial writes the same binary score to `verifier/reward.txt` and `verifier/reward.json`. The full evaluation is in `verifier/evaluation.json` and the score explanation is in `verifier/details.json`. The dataset includes `metric.py` and `score_types.json` for hosted grading. The mean reward is the pass fraction of scored attempts. Check Harbor's exception count before reporting it.

Harbor's [error policy](https://docs.harborframework.com/jobs/error-classification) can count a reward even when the agent raised an exception. The collector rejects failed direct and replay trials so a missing record or provider failure cannot silently lower the score. For standard agents it uses Harbor's valid rewards, including graded timeouts.

| Mode | Reward of 1 |
| --- | --- |
| Numeric | Meets the evaluator's precision threshold at every point and receives a compliant majority |
| Benchmark | Validator accepts the witness and its metric strictly beats the baseline |
| Construction | Validator accepts the witness |

Missing and malformed answers score zero. A broken verifier or missing validator import raises an infrastructure error. The original 300-second execution and 600-second validator limits apply. Harbor allows 4,800 seconds for the agent and 1,200 seconds for the verifier, extended to 3,600 seconds for numeric review.

Numeric tasks reference `GOOGLE_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` and the three `COMPLIANCE_*` settings in the verifier environment. Only supply credentials needed by the job. For the default Gemini reviewer, provide `GEMINI_API_KEY` or `GOOGLE_API_KEY`. For OpenAI, provide `OPENAI_API_KEY` and set `COMPLIANCE_PROVIDER=openai`. See the [reviewer settings](README.md#numeric-review) for model and effort overrides. Review only runs after a numeric match and may incur five billable calls per match, including during replay or regrading. An unavailable reviewer or inconclusive vote records `compliance_indeterminate` and earns zero. There is no automatic numerical-only fallback.

## Results and regrading

Harbor stores the job configuration, results and individual trial directories under `jobs/<name>/`. The collector writes `config.json` for aggregation and reconstructs `evaluation.jsonl` and `summary.json` in dataset order, including the original compliance diagnostics, baseline comparisons and solvability breakdown. It reads the final Harbor reward index to exclude superseded retries. It requires one dataset, one agent/model, one attempt per problem and a complete set of valid rewards. For multiple attempts use Harbor's native metrics.

```bash
harbor jobs resume -p jobs/horizon-direct
python scripts/collect_harbor.py jobs/horizon-direct -o results/horizon-direct
harbor jobs regrade jobs/horizon-direct -p harbor-tasks/expanded
```

Resume only an interrupted job. Regrading creates a new job from saved artifacts. Supply reviewer variables in the shell for regrading and point `-p` at a fresh export to use updated validators. Keep the original tasks available for resume. Collected outputs work with `scripts/aggregate_results.py` for disjoint splits.

For older jobs that recorded bare problem IDs in `task_name`, pass `--legacy-task-names` to the exporter when preparing tasks for regrading. Harbor requires the task names to match the original job exactly.

## Verify changes

```bash
pytest -q tests/test_harbor.py
HORIZONMATH_DOCKER_TEST=1 pytest -q tests/test_harbor.py -k harbor_docker
```

The first command checks exports, isolated packaged fixtures, mocked reviewer outcomes, all scoring paths, custom agents and result conversion. The second runs Harbor's real Docker oracle and no-answer jobs. Neither test needs a provider key.
