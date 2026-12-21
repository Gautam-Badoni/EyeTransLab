"""Train a single configured model; run from the repository root."""
import argparse
from src.train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    a = p.parse_args()
    train(a.model, a.config)


if __name__ == "__main__":
    main()
