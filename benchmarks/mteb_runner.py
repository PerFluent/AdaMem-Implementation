from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adadem.config_loader import load_yaml_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an MTEB embedding benchmark for adadem-related models.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "adadem" / "config" / "benchmark.yaml"), help="Benchmark YAML config path.")
    parser.add_argument("--model", default=None, help="Override SentenceTransformer model name.")
    parser.add_argument("--task", default=None, help="Override single MTEB task name.")
    args = parser.parse_args()

    payload = load_yaml_file(args.config)
    configured_model = ((payload.get("embedding") or {}).get("local_model")) or "sentence-transformers/all-MiniLM-L6-v2"
    configured_task = ((payload.get("benchmark") or {}).get("task")) or "Banking77Classification"
    model_name = args.model or configured_model
    task_name = args.task or configured_task

    try:
        from mteb import MTEB
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "MTEB and sentence-transformers are required. Install optional benchmark dependencies first."
        ) from exc

    model = SentenceTransformer(model_name)
    evaluation = MTEB(tasks=[task_name])
    results = evaluation.run(model, output_folder=str(PROJECT_ROOT / "mteb_results"))
    print(results)


if __name__ == "__main__":
    main()
