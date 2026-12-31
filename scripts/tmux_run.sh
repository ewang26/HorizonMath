#!/usr/bin/env bash
# Run HorizonMath in tmux. Extra arguments go directly to the selected CLI.
set -eo pipefail
cd "$(dirname "$0")/.."
phase=both
resume=
args=()
while (( $# )); do
    case "$1" in
        --phase) phase="${2:?Missing --phase value}"; shift 2 ;;
        --resume) resume="${2:?Missing --resume directory}"; shift 2 ;;
        --resume=*) resume="${1#*=}"; shift ;;
        *) args+=("$1"); shift ;;
    esac
done

case "$phase" in
    both|generate)
        command=(uv run scripts/run_benchmark.py)
        if [[ -n "$resume" ]]; then
            command+=(--resume "$resume")
        else
            command+=(--parallel 5)
        fi
        if [[ "$phase" == both ]]; then command+=(--evaluate); fi
        ;;
    evaluate)
        : "${resume:?--phase evaluate requires --resume DIR}"
        command=(uv run scripts/evaluate_responses.py "$resume")
        ;;
    *) echo "Expected --phase generate, evaluate or both" >&2; exit 2 ;;
esac

mkdir -p results
log="$PWD/results/tmux_run_$(date +%Y%m%d_%H%M%S).log"
tmux new-session -d -s openmath bash -c '
    set -o pipefail
    log=$1
    shift
    "$@" 2>&1 | tee "$log"
' bash "$log" "${command[@]}" "${args[@]}"
echo "Attach with tmux attach -t openmath"
echo "Log: $log"
