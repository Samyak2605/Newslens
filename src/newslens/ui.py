from __future__ import annotations

import json
from functools import lru_cache

import gradio as gr

from newslens.logging_utils import configure_logging
from newslens.service import NewsLensService

configure_logging()


@lru_cache(maxsize=1)
def get_service() -> NewsLensService:
    return NewsLensService()


def _render_documents(response) -> str:
    rows = []
    for doc in response.documents:
        rows.append(
            "\n".join(
                [
                    f"Headline: {doc.headline}",
                    f"Category: {doc.category}",
                    f"Authors: {doc.authors}",
                    f"Date: {doc.date}",
                    f"Score: {doc.score}",
                    f"Source: {doc.source}",
                    f"Text: {doc.text}",
                ]
            )
        )
    return "\n\n---\n\n".join(rows) if rows else "No documents retrieved."


def _render_latency(response) -> str:
    return json.dumps(response.latency_ms, indent=2)


def search_tab(query, category, start_date, end_date, retrieval_mode, top_k):
    response = get_service().search(query, retrieval_mode, int(top_k), category or None, start_date or None, end_date or None)
    return _render_documents(response), "\n".join(response.citations), _render_latency(response)


def summarize_tab(query, category, start_date, end_date, retrieval_mode, top_k, summary_style):
    response = get_service().summarize(
        query=query,
        summary_style=summary_style,
        retrieval_mode=retrieval_mode,
        top_k=int(top_k),
        category=category or None,
        start_date=start_date or None,
        end_date=end_date or None,
    )
    return response.answer or "", _render_documents(response), "\n".join(response.citations), _render_latency(response)


def chat_tab(history_json, query, category, start_date, end_date, retrieval_mode, top_k):
    history = json.loads(history_json) if history_json else []
    response = get_service().chat(
        query=query,
        messages=history,
        retrieval_mode=retrieval_mode,
        top_k=int(top_k),
        category=category or None,
        start_date=start_date or None,
        end_date=end_date or None,
    )
    return (
        response.rewritten_query or query,
        response.answer or "",
        _render_documents(response),
        "\n".join(response.citations),
        _render_latency(response),
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="NewsLens") as demo:
        gr.Markdown("# NewsLens\nMulti-document news intelligence with hybrid RAG.")

        with gr.Tab("Search & Summarize"):
            with gr.Row():
                query = gr.Textbox(label="Query")
                category = gr.Textbox(label="Category Filter")
                start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)")
                end_date = gr.Textbox(label="End Date (YYYY-MM-DD)")
            with gr.Row():
                retrieval_mode = gr.Dropdown(
                    choices=["semantic", "hybrid", "hybrid_rerank"],
                    value="hybrid_rerank",
                    label="Retrieval Mode",
                )
                top_k = gr.Slider(minimum=1, maximum=12, step=1, value=6, label="Top K")
                summary_style = gr.Dropdown(
                    choices=["one_line", "short", "detailed"],
                    value="short",
                    label="Summary Style",
                )
            search_btn = gr.Button("Search")
            sum_btn = gr.Button("Summarize")
            search_docs = gr.Textbox(label="Retrieved Documents", lines=18)
            search_citations = gr.Textbox(label="Citations", lines=6)
            search_latency = gr.Textbox(label="Latency Metrics", lines=6)
            summary_text = gr.Textbox(label="Summary", lines=8)
            summary_docs = gr.Textbox(label="Retrieved Documents", lines=18)
            summary_citations = gr.Textbox(label="Citations", lines=6)
            summary_latency = gr.Textbox(label="Latency Metrics", lines=6)

            search_btn.click(
                fn=search_tab,
                inputs=[query, category, start_date, end_date, retrieval_mode, top_k],
                outputs=[search_docs, search_citations, search_latency],
            )
            sum_btn.click(
                fn=summarize_tab,
                inputs=[query, category, start_date, end_date, retrieval_mode, top_k, summary_style],
                outputs=[summary_text, summary_docs, summary_citations, summary_latency],
            )

        with gr.Tab("Chat with News"):
            history_json = gr.Textbox(
                label="Chat History JSON",
                value='[{"role":"user","content":"What has happened in business news?"}]',
                lines=4,
            )
            chat_query = gr.Textbox(label="Follow-up Query")
            chat_category = gr.Textbox(label="Category Filter")
            chat_start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)")
            chat_end_date = gr.Textbox(label="End Date (YYYY-MM-DD)")
            chat_mode = gr.Dropdown(
                choices=["semantic", "hybrid", "hybrid_rerank"],
                value="hybrid_rerank",
                label="Retrieval Mode",
            )
            chat_top_k = gr.Slider(minimum=1, maximum=12, step=1, value=6, label="Top K")
            chat_btn = gr.Button("Chat")
            rewritten_query = gr.Textbox(label="Query Rewriting", lines=2)
            chat_answer = gr.Textbox(label="Grounded Answer", lines=10)
            chat_docs = gr.Textbox(label="Retrieved Documents", lines=18)
            chat_citations = gr.Textbox(label="Citations", lines=6)
            chat_latency = gr.Textbox(label="Latency Metrics", lines=6)

            chat_btn.click(
                fn=chat_tab,
                inputs=[history_json, chat_query, chat_category, chat_start_date, chat_end_date, chat_mode, chat_top_k],
                outputs=[rewritten_query, chat_answer, chat_docs, chat_citations, chat_latency],
            )

        with gr.Tab("Trend Analysis"):
            trend_query = gr.Textbox(label="Trend Query", value="What are recent trends in AI?")
            trend_category = gr.Textbox(label="Category Filter", value="TECH")
            trend_start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)")
            trend_end_date = gr.Textbox(label="End Date (YYYY-MM-DD)")
            trend_btn = gr.Button("Analyze Trends")
            trend_answer = gr.Textbox(label="Trend Analysis", lines=10)
            trend_docs = gr.Textbox(label="Retrieved Documents", lines=18)
            trend_citations = gr.Textbox(label="Citations", lines=6)
            trend_latency = gr.Textbox(label="Latency Metrics", lines=6)

            def trend_tab(query, category, start_date, end_date):
                response = get_service().chat(
                    query=query,
                    messages=[],
                    retrieval_mode="hybrid_rerank",
                    top_k=8,
                    category=category or None,
                    start_date=start_date or None,
                    end_date=end_date or None,
                )
                return response.answer or "", _render_documents(response), "\n".join(response.citations), _render_latency(response)

            trend_btn.click(
                fn=trend_tab,
                inputs=[trend_query, trend_category, trend_start_date, trend_end_date],
                outputs=[trend_answer, trend_docs, trend_citations, trend_latency],
            )

    return demo
