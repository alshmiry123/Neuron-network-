from __future__ import annotations

import argparse

from .simulation import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 6G network slicing simulator")
    parser.add_argument("config", help="Path to YAML configuration")
    args = parser.parse_args()
    df = run_simulation(args.config)
    print(df.tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
