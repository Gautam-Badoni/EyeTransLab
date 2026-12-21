"""Train each configured architecture using a shared split."""
import argparse
from src.utils import load_config
from src.train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    a = p.parse_args()
    cfg = load_config(a.config)
    if cfg.get("run_name") and len(cfg["models"]) > 1:
        p.error("Remove the shared run_name to avoid overwriting separate models.")
    failures = []
    for key in cfg["models"]:
        print("\n" + "=" * 72 + "\nTRAINING " + key + "\n" + "=" * 72)
        try:
            train(key, a.config)
        except Exception as exc:
            failures.append(key)
            print(f"FAILED {key}: {type(exc).__name__}: {exc}")
    if failures:
        raise SystemExit("Failed models: " + ", ".join(failures))


if __name__ == "__main__":
    main()
