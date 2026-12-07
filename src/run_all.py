"""M10: run phases 2/3 end to end (after `python -m src.integrate`)."""
import time

from . import axis3, config, evaluate, explain, report, shortcuts, splits, train_classical
from .results import record_timing, write_json


def gpu_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def transformer_step() -> None:
    if not gpu_available():
        print("M7 skipped: no CUDA GPU. Run notebooks/transformer_colab.ipynb, copy test_predictions_camelbert.csv "
              "and transformer.json into reports/results/, then run python -m src.evaluate.")
        return
    from . import train_transformer

    train_transformer.run()


def token_stats_step() -> None:
    try:
        from . import train_transformer

        write_json(config.RESULTS_DIR / "token_lengths.json", train_transformer.token_length_stats())
    except Exception as exc:  # transformers missing or no network: the report says so
        print(f"token length statistics skipped: {exc!r}")


def demo_step() -> None:
    import app

    app.smoke()


STEPS = [
    ("M1 split", splits.run),
    ("M3 classical", train_classical.run),
    ("M7 transformer", transformer_step),  # before M4 so the evaluation picks its predictions up
    ("M4 evaluate", evaluate.run),
    ("M5 shortcuts", shortcuts.run),
    ("M6 explain", explain.run),
    ("M8 axis3", axis3.run),
    ("token lengths", token_stats_step),
    ("M9 demo smoke test", demo_step),
]


def run() -> None:
    start = time.perf_counter()
    steps = {}
    for name, fn in STEPS:
        t = time.perf_counter()
        print(f"== {name}", flush=True)
        fn()
        steps[name] = time.perf_counter() - t
        print(f"   {steps[name]:.1f} s", flush=True)
    total = time.perf_counter() - start
    record_timing("run_all", {"steps_seconds": steps, "total_seconds": total, "gpu": gpu_available()})
    report.run()
    print(f"total {total / 60:.1f} min")


if __name__ == "__main__":
    run()
