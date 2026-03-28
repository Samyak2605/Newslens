from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from newslens.evaluation import ensure_eval_queries, run_ragas_evaluation


def main() -> None:
    ensure_eval_queries()
    df = run_ragas_evaluation()
    output_path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "ragas_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved evaluation results to {output_path}")


if __name__ == "__main__":
    main()
