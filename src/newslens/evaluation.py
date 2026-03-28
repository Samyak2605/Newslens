from __future__ import annotations

import json
import logging

import pandas as pd

from newslens.config import settings
from newslens.schemas import EvalRow
from newslens.service import NewsLensService

logger = logging.getLogger(__name__)


def ensure_eval_queries() -> list[EvalRow]:
    settings.eval_queries_path.parent.mkdir(parents=True, exist_ok=True)
    if settings.eval_queries_path.exists():
        with settings.eval_queries_path.open() as handle:
            return [EvalRow(**row) for row in json.load(handle)]

    queries = build_default_eval_queries()
    with settings.eval_queries_path.open("w") as handle:
        json.dump([query.model_dump() for query in queries], handle, indent=2)
    return queries


def build_default_eval_queries() -> list[EvalRow]:
    prompts = [
        ("What are recent trends in AI?", "Trend analysis about AI-related coverage.", "TECH", "trend"),
        ("Summarize business headlines about airlines.", "Summary of airline-related business coverage.", "BUSINESS", "summary"),
        ("What happened in U.S. news around public health?", "Reasoned answer from U.S. news and health stories.", "U.S. NEWS", "reasoning"),
        ("Find sports stories about wins or championships.", "Search answer based on sports coverage.", "SPORTS", "search"),
    ]
    queries: list[EvalRow] = []
    for idx in range(40):
        prompt, expected, category, intent = prompts[idx % len(prompts)]
        queries.append(
            EvalRow(
                query=prompt,
                expected_answer=f"{expected} Evaluation sample {idx + 1}.",
                category=category,
                intent=intent,
            )
        )
    return queries


def run_ragas_evaluation() -> pd.DataFrame:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevance, context_precision, context_recall, faithfulness
    except ImportError as exc:
        raise RuntimeError("RAGAS is not installed. Install dependencies first.") from exc

    service = NewsLensService()
    eval_rows = ensure_eval_queries()
    records = []
    for mode in ["semantic", "hybrid", "hybrid_rerank"]:
        for row in eval_rows:
            response = service.chat(
                query=row.query,
                messages=[],
                retrieval_mode=mode,
                top_k=6,
                category=row.category,
                start_date=row.start_date,
                end_date=row.end_date,
            )
            records.append(
                {
                    "question": row.query,
                    "answer": response.answer or "",
                    "contexts": [doc.text for doc in response.documents],
                    "ground_truth": row.expected_answer,
                    "mode": mode,
                }
            )

    df = pd.DataFrame(records)
    score_frames = []
    for mode in df["mode"].unique():
        subset = Dataset.from_pandas(df[df["mode"] == mode][["question", "answer", "contexts", "ground_truth"]].reset_index(drop=True))
        scores = evaluate(
            subset,
            metrics=[faithfulness, answer_relevance, context_precision, context_recall],
        )
        mode_df = scores.to_pandas()
        mode_df["mode"] = mode
        score_frames.append(mode_df)
    return pd.concat(score_frames, ignore_index=True)
