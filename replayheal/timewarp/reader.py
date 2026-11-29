"""Cheap 'reader' for question-answering scripts: answer from the pages the replay visited."""
from __future__ import annotations

PROMPT = """You are answering a question about products in an online shop, using only the page texts below
(captured while browsing). If the pages do not contain the answer, reply exactly: N/A

QUESTION: {goal}

{pages}

Reply with one short sentence that starts with the direct answer (Yes/No, the number with its units, or the
item's name), followed by at most a brief justification."""


def make_reader(llm, max_pages: int = 8, page_chars: int = 3000):
    def read(goal: str, pages: list[str]):
        body = "\n\n".join(f"--- PAGE {k + 1} ---\n{p[:page_chars]}" for k, p in enumerate(pages[-max_pages:]))
        text, u = llm.complete(PROMPT.format(goal=goal, pages=body))
        return text.strip().splitlines()[0] if text.strip() else "N/A", u
    return read
