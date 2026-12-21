"""Part E: conversation memory for the care agent.

Three parts:
- the conversation buffer: every turn as {"role": "user" or "AI", "text": ...};
- key facts: name, city and last order ID, read only through dict.get;
- vector memory: every user turn embedded with all-MiniLM-L6-v2 and stored
  with its turn number, searched by recall(query, k=2).

history_for_prompt() is the context-window guard: the most recent turns that
fit within MAX_CONTEXT_TOKENS (tokens approximated as whitespace-separated
words). Older turns leave only that view; they stay in the buffer, the vector
memory and the key facts.
"""
import re

import numpy as np

from src.embeddings import embed_texts
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150
NAME_PATTERN = re.compile(r"\b(?:I am|I'm|my name is)\s+([A-Z][a-zA-Z]+)", flags=re.IGNORECASE)
CITY_PATTERN = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
ORDER_ID_PATTERN = re.compile(r"\bORD\d{6}\b")
NOT_GIVEN = "not given"


def count_tokens(text):
    """Approximate token count: the number of whitespace-separated words."""
    return len(str(text).split())


class Memory:
    """Conversation buffer, key facts and vector memory of one session."""

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []          # dicts: turn, text, vector
        self.turn = 0

    # ---------------------------------------------------------- key facts
    def update_key_facts(self, message):
        """Update name, city and last order ID from a user message; returns
        the facts that changed this turn. A name must start with a capital
        letter (so "I am fine" is not a name)."""
        changed = {}
        name = NAME_PATTERN.search(message)
        if name and name.group(1)[0].isupper():
            changed["name"] = name.group(1)
        city = CITY_PATTERN.search(message)
        if city:
            changed["city"] = city.group(1)
        order_ids = ORDER_ID_PATTERN.findall(message)
        if order_ids:
            changed["last_order_id"] = order_ids[-1]
        self.key_facts.update(changed)
        return changed

    def fact(self, key, default=NOT_GIVEN):
        """One key fact, or the default when it was never mentioned."""
        return self.key_facts.get(key, default)

    def key_facts_text(self):
        """The key facts as one sentence for a [MEMORY] context chunk."""
        return (f"Your name is {self.fact('name')}, your city is {self.fact('city')}, and the "
                f"last order you mentioned is {self.fact('last_order_id', 'none yet')}.")

    # ------------------------------------------------------------- buffer
    def add_turn(self, role, text):
        """Append one turn to the conversation buffer."""
        self.buffer.append({"role": role, "text": text})

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """The most recent buffer turns whose total word count fits within
        max_tokens, oldest first. Stops at the first turn that does not fit,
        so the view is always a contiguous recent window."""
        view, used = [], 0
        for turn in reversed(self.buffer):
            tokens = count_tokens(turn["text"])
            if used + tokens > max_tokens:
                break
            view.append(turn)
            used += tokens
        return list(reversed(view))

    def buffer_view_stats(self, max_tokens=MAX_CONTEXT_TOKENS):
        """Tokens in the buffer view, turns in the view and in the buffer,
        and whether older turns were dropped from the view."""
        view = self.history_for_prompt(max_tokens)
        return {"view_tokens": sum(count_tokens(t["text"]) for t in view),
                "view_turns": len(view), "buffer_turns": len(self.buffer),
                "buffer_tokens": sum(count_tokens(t["text"]) for t in self.buffer),
                "dropped": len(view) < len(self.buffer)}

    # ------------------------------------------------------ vector memory
    def remember(self, turn, text):
        """Embed one user turn and store it with its turn number."""
        if text.strip():
            vector = embed_texts([text])[0]
            self.vector_memory.append({"turn": turn, "text": text, "vector": vector})

    def recall(self, query, k=2):
        """The k stored user turns most similar to the query by cosine
        similarity, highest first, as dicts with turn, text and similarity."""
        if not self.vector_memory or not query.strip():
            return []
        matrix = np.array([entry["vector"] for entry in self.vector_memory])
        scores = cosine_sim(embed_texts([query])[0], matrix)
        order = np.argsort(-scores, kind="stable")[:k]
        return [{"turn": self.vector_memory[i]["turn"], "text": self.vector_memory[i]["text"],
                 "similarity": float(scores[i])} for i in order]
