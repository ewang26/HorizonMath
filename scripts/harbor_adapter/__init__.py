"""Public instruction format for HorizonMath tasks and the direct-response agent."""

from prompts import SYSTEM_MESSAGES


def package_name(problem_id: str) -> str:
    """The registry name is lowercase. Directory and problem IDs retain case."""
    return f"horizonmath/{problem_id.lower()}"


def instruction_prefix(mode: str) -> str:
    return (
        SYSTEM_MESSAGES[mode] + "\n\n"
        "Save your final answer in /logs/artifacts/solution.py as self-contained "
        "Python 3.12 source. Include all imports and helpers in this file. The "
        "verifier calls proposed_solution in a fresh environment with mpmath "
        "precision set to 110 decimal places. Return the result without printing. "
        "Only this file is graded.\n\n"
    )
