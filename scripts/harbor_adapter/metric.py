# /// script
# dependencies = []
# ///
"""Mean binary reward over graded attempts."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input-path", type=Path, required=True)
    parser.add_argument("-o", "--output-path", type=Path, required=True)
    args = parser.parse_args()

    rows = (
        json.loads(line)
        for line in args.input_path.read_text().splitlines()
        if line.strip()
    )
    rewards = [row["reward"] for row in rows if row is not None]
    if not rewards:
        parser.error("No graded attempts")
    mean = sum(rewards) / len(rewards)
    args.output_path.write_text(json.dumps({"reward": mean}, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
