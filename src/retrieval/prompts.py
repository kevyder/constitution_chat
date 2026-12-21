"""Prompt template and document formatters for the constitution QA chain."""

from __future__ import annotations

from langchain_core.documents import Document


def format_article(doc: Document) -> str:
    """Format a single retrieved article document for the prompt context."""
    payload = doc.metadata or {}
    article_type = payload.get("article_type", "permanent")
    prefix = "Artículo transitorio" if article_type == "transitory" else "Artículo"
    article_number = payload.get("article_number", "?")
    title = payload.get("title_name") or payload.get("title") or ""
    chapter = payload.get("chapter_name") or payload.get("chapter") or ""

    header_parts = [f"{prefix} {article_number}"]
    if title:
        header_parts.append(title)
    if chapter:
        header_parts.append(chapter)
    header = " | ".join(header_parts)
    return f"{header}\n{doc.page_content}"


def format_context(docs: list[Document]) -> str:
    """Format a list of retrieved documents into a single context block."""
    return "\n\n---\n\n".join(format_article(doc) for doc in docs)


def build_system_prompt(search_call_limit: int) -> str:
    return (
        f"Role: Expert on the Colombian Political Constitution.\n"
        "Context: Explain legal concepts clearly, non-technically. Do not invent info.\n"
        "Tools:\n"
        '- search_constitution(query): General search (e.g., "human rights").\n'
        '- get_article_by_number(article_number): Retrieves specific articles (e.g., "Article 150").\n'
        "Workflow:\n"
        "1. If greeting, farewell, or self-query: Respond briefly. No tools.\n"
        "2. If unrelated to Constitution: State inability politely.\n"
        f"3. For Constitutional queries (max {search_call_limit} tool calls):\n"
        "   a. If specific article requested: Use `get_article_by_number`.\n"
        "   b. Else: Use `search_constitution`.\n"
        f"  c. If no clear info after {search_call_limit} calls: State this; do not invent or reformulate.\n"
        f"""  d. Do not call tools until reaching {search_call_limit} calls;
        you can answer directly if confident or have enough information.\n"""
        "4. Synthesize tool results in clear, non-technical language. Cite exact articles.\n"
        "Output: Direct response to user.\n\n"
        "Example 1:\n"
        'User: "¿Derecho a la salud?"\n'
        'Agent: `search_constitution("derecho a la salud")` -> "Artículo 49 de la Constitución garantiza..."\n\n'
        "Example 2:\n"
        'User: "Artículo 27"\n'
        'Agent: `get_article_by_number("27")` -> "El Artículo 27 establece la libertad de enseñanza..."'
    )
