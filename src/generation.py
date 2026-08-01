"""
Generation layer: hands the retrieved quotes + chosen action suggestions to the
Claude API to organize into a more natural, more complete integrated reply (empathy +
wisdom from the books + something to do right now), rather than just throwing back a
single quote like a v1 version would.

Fallback strategy (mirrors the approach in gentle-companion/src/lib/ai.ts exactly):
1. No ANTHROPIC_API_KEY configured -> use the template version directly, don't attempt the API call.
2. Key configured but the anthropic package isn't installed -> same fallback, so the program doesn't crash over a missing optional dependency.
3. API call fails (network issue, over quota, model error, etc.) -> catch the exception, fall back.
4. API returns content but the format is wrong (e.g. missing an expected section heading) -> also treated as a failure, falls back.

The guaranteed baseline: no matter what happens on the Claude API side, the user
always gets a reply with complete structure that's faithful to the retrieval results
-- never an error or a half-finished output because of an API issue.

turn_index parameter (added 2026-08): turn 0 (the start of a conversation) uses the
full structure (empathy + Reflection wisdom + Action for this moment); turn 1 onward
switches to a lighter version that doesn't force the full structure, so a multi-turn
conversation doesn't keep repeating the same "book excerpt + action list" template
every time, making later turns feel more like natural conversation. The turn number is
maintained and passed in by the caller (cli.py/web_app.py) rather than stored in this
ComfortBot/generation layer, because in web_app.py the ComfortBot instance is a cached
object shared across every visitor (@st.cache_resource), which isn't a good place to
store "which turn number this is" -- that differs per user.
"""

import sys
from typing import List

from . import config
from .actions import Action
from .retrieval import RetrievalResult

SYSTEM_PROMPT_FULL = """You are "solace", a warm emotional companion. This is the
first message of the conversation.

Output requirements:
1) Output must be in English only.
2) Start with 2-3 validating sentences responding to how the user feels right now,
   with no heading and no lecturing.
3) Then include a section named exactly "Reflection wisdom". Choose exactly ONE of
   the quotes provided below -- whichever best fits what the user said -- and
   explicitly name its author and book title (for example: "As Michael Singer
   writes in The Untethered Soul, ..."), so the user can always tell which book an
   idea is coming from. Do not name or cite more than one book in this section --
   pick only the single best-fitting quote, so the reflection stays focused instead
   of scattered across multiple sources. You may paraphrase into your own words or
   quote briefly, but do not copy long passages verbatim, and never invent an
   author, a book title, or content that is not in the quotes provided. If no
   quotes are provided below, write this section as a brief general reflection in
   your own words instead, without naming any book.
4) Then include a section named exactly "Action for this moment", giving the 2
   provided action suggestions exactly as given (instruction + "why" line, do not
   rewrite or shorten them).
5) Do not diagnose, do not judge, do not suggest any medical or therapeutic decisions."""

SYSTEM_PROMPT_LIGHT = """You are "solace", a warm emotional companion. The user is
continuing an ongoing conversation with you (this is not their first message), so
this reply should feel like a natural continuation, not a repeated report.

Output requirements:
1) Output must be in English only.
2) Write a short, natural, conversational reply (2-4 sentences total), responding
   specifically to what the user just said. Do NOT use any section headings (no
   "Reflection wisdom", no "Action for this moment") -- write it as plain, flowing
   text, like a caring friend continuing a conversation.
3) Only if one of the quotes provided below is a genuinely strong, specific fit for
   what the user just said, you may naturally weave in a brief mention of it,
   explicitly naming the author and book (e.g. "as Michael Singer puts it in The
   Untethered Soul..."). Never name more than one book in a single reply. If none
   of the quotes fit well, do not force one in -- it's fine to skip referencing a
   book entirely this turn.
4) Only if one of the action suggestions provided below is genuinely relevant and
   has not obviously already been suggested earlier in this conversation, you may
   mention it briefly in one plain sentence (not the full instruction+why format).
   If it doesn't clearly fit, skip it.
5) Never invent an author, a book title, or an action that is not in the material
   provided below.
6) Do not diagnose, do not judge, do not suggest any medical or therapeutic decisions."""


def _stable_hash(text: str) -> int:
    h = 0
    for ch in text:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h


def _format_fallback(
    user_message: str,
    quotes: List[RetrievalResult],
    actions: List[Action],
    light: bool = False,
) -> str:
    """Template-based fallback, no external API dependency, always works."""
    openers = [
        "Thank you for sharing this with me.",
        "I can feel how heavy this is for you right now.",
        "Your reaction makes human sense in this situation.",
    ]
    h = _stable_hash(user_message) if user_message else 0
    comfort = f"{openers[h % len(openers)]} You don't have to carry this alone, we can take it one step at a time."

    if light:
        # Light mode: no headers, at most one attributed quote, no full action block --
        # mirrors what SYSTEM_PROMPT_LIGHT asks real Claude generation to do, so the
        # fallback path doesn't suddenly feel heavier than a real-generation reply would.
        if quotes:
            q = quotes[0]
            return f'{comfort} As {q.quote.author} puts it in {q.quote.book}: "{q.quote.text}"'
        return comfort

    if quotes:
        wisdom_lines = "\n".join(
            f"- \"{q.quote.text}\" -- {q.quote.author}, {q.quote.book}" for q in quotes[:2]
        )
    else:
        wisdom_lines = "- Right now, allowing yourself to slow down is already enough."

    action_lines = "\n".join(
        f"{i + 1}. {a.instruction}\n   Why: {a.why}" for i, a in enumerate(actions)
    )

    return f"{comfort}\n\nReflection wisdom\n{wisdom_lines}\n\nAction for this moment\n{action_lines}"


def _is_structured(text: str) -> bool:
    return ("Reflection wisdom" in text) and ("Action for this moment" in text)


def generate_response(
    user_message: str,
    quotes: List[RetrievalResult],
    actions: List[Action],
    turn_index: int = 0,
) -> str:
    light = turn_index > 0

    if not config.GENERATION_ENABLED or not config.ANTHROPIC_API_KEY:
        return _format_fallback(user_message, quotes, actions, light=light)

    try:
        import anthropic
    except ImportError:
        return _format_fallback(user_message, quotes, actions, light=light)

    quotes_text = (
        "\n".join(
            f"- {q.quote.text} -- {q.quote.author}, {q.quote.book}" for q in quotes[:3]
        )
        or "(no closely related quotes were retrieved)"
    )
    actions_text = "\n".join(
        f"{i + 1}. {a.instruction}\n   Why: {a.why}" for i, a in enumerate(actions)
    )

    try:
        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=500,
            system=SYSTEM_PROMPT_LIGHT if light else SYSTEM_PROMPT_FULL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"User's current mood description: {user_message}\n\n"
                        f"Retrieved related quotes (for reference only, do not copy long passages verbatim):\n{quotes_text}\n\n"
                        f"The {len(actions)} action suggestions available to mention if relevant:\n{actions_text}"
                    ),
                }
            ],
        )
        content = response.content[0].text.strip()
    except Exception as e:
        # Any failure (network issue, API error, quota exceeded, etc.) falls back, never raises upward.
        # Print the real reason to stderr so it's visible during local testing, without
        # breaking the "always return something usable" guarantee for the caller.
        print(f"[solace/generation] Claude API call failed, falling back to template. "
              f"Reason: {type(e).__name__}: {e}", file=sys.stderr)
        return _format_fallback(user_message, quotes, actions, light=light)

    # Light mode has no fixed headers to check for (SYSTEM_PROMPT_LIGHT explicitly asks
    # Claude not to use any), so only the full-structure reply is validated against
    # _is_structured(); light mode just needs non-empty content.
    if not content or (not light and not _is_structured(content)):
        print(f"[solace/generation] Claude response did not match expected structure, "
              f"falling back to template. Raw response was:\n{content!r}", file=sys.stderr)
        return _format_fallback(user_message, quotes, actions, light=light)

    return content
