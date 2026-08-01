"""
Main entry point that wires together data_loader / embedding_backend / retrieval /
safety. The CLI and Streamlit interfaces only need to call ComfortBot here -- they
don't need to know about the internals.
"""

import os
import sys
from typing import Dict

from . import config
from .actions import pick_actions
from .data_loader import load_quotes
from .embedding_backend import get_embedding_backend
from .generation import generate_response
from .retrieval import QuoteIndex
from .safety import detect_crisis

# data/quotes_real.jsonl ships with this repo, but just in case someone deletes it,
# forks without it, or points SOLACE_DATA_PATH at a file that doesn't exist -- rather
# than crashing with FileNotFoundError, fall back to the placeholder sample data that
# always ships with the repo, and print a clear message about what happened.
_FALLBACK_DATA_PATH = "data/quotes_placeholder.jsonl"


class ComfortBot:
    def __init__(self, data_path: str = None, embedding_backend: str = None):
        data_path = data_path or config.DATA_PATH
        backend_name = embedding_backend or config.EMBEDDING_BACKEND

        if not os.path.exists(data_path):
            print(
                f"[solace] '{data_path}' not found. Falling back to sample data: "
                f"'{_FALLBACK_DATA_PATH}'. To use a different data file, add it at "
                f"that path or set the SOLACE_DATA_PATH environment variable.",
                file=sys.stderr,
            )
            data_path = _FALLBACK_DATA_PATH

        self.quotes = load_quotes(data_path)
        self.backend = get_embedding_backend(
            backend_name, model_name=config.SENTENCE_TRANSFORMER_MODEL
        )
        self.index = QuoteIndex(self.quotes, self.backend)
        self.index.build()

    def respond(self, user_text: str, turn_index: int = 0, exclude_quote_ids: set = None) -> Dict:
        """
        Returns a dict rather than a plain string, so the CLI/web interfaces can each
        decide how to display "sources" and "action suggestions" (e.g. the web
        interface might want a collapsible citation list).

        Flow: safety check -> retrieve relevant quotes -> pick action suggestions ->
        hand off to the generation layer (Claude API, or the template fallback if no
        key is configured / the call fails) to assemble the final reply.

        turn_index: which turn of the current conversation this is (starting at 0).
        Maintained and passed in by the caller (cli.py/web_app.py), not stored inside
        ComfortBot itself -- because in web_app.py, the ComfortBot instance is a cached
        object shared across every visitor (@st.cache_resource), so it's not a good
        place to store "which turn number this is", which differs per user. Turn 0
        gets the full "empathy + Reflection wisdom + Action" structure; later turns
        switch to a lighter, more conversational reply, so a multi-turn conversation
        doesn't keep getting the exact same template every time.

        exclude_quote_ids: the set of quote ids already cited earlier in this same
        conversation, likewise maintained and accumulated by the caller (see the "id"
        field on each entry in the returned sources list) -- passing this in makes
        retrieval skip those quotes, so the same conversation doesn't keep citing the
        same line over and over.

        Return structure:
            {"type": "crisis" | "response", "message": str, "sources": [...], "actions": [...]}
        """
        if not user_text or not user_text.strip():
            return {"type": "no_match", "message": "Tell me how you're feeling right now.", "sources": [], "actions": []}

        # The safety check always runs first, taking priority over generating a full
        # reply -- if a crisis keyword is hit, return help resources directly without
        # entering the retrieval/generation flow.
        if detect_crisis(user_text):
            return {"type": "crisis", "message": config.CRISIS_RESOURCE_MESSAGE, "sources": [], "actions": []}

        results = self.index.search(user_text, top_k=config.TOP_K, exclude_ids=exclude_quote_ids)
        results = [r for r in results if r.score >= config.MIN_SIMILARITY]

        actions = pick_actions(user_text, top_n=config.N_ACTIONS)
        message = generate_response(user_text, results, actions, turn_index=turn_index)

        sources = [
            {
                "id": r.quote.id,
                "book": r.quote.book,
                "author": r.quote.author,
                "text": r.quote.text,
                "score": round(r.score, 3),
            }
            for r in results
        ]
        action_payload = [{"instruction": a.instruction, "why": a.why} for a in actions]

        return {"type": "response", "message": message, "sources": sources, "actions": action_payload}
