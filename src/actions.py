"""
Action library -- ported from your earlier code_healing/gentle-companion ACTION_LIBRARY
design (src/lib/ai.ts), now used directly in English to match the project's English
deployment. Each action pairs a concrete, doable-in-minutes instruction with a short
evidence-based "why" (neuroscience / psychology / behavioral medicine) -- not made-up
comfort talk.

Same logic as gentle-companion's pickActions(): match the user's message against each
action's tags, take the top 2 matches; if fewer than 2 match, fall back to a
deterministic hash-based selection (not real randomness -- the same input always
selects the same fallback actions, which keeps debugging and tests reproducible).
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Action:
    instruction: str
    why: str
    tags: List[str]


ACTION_LIBRARY: List[Action] = [
    Action(
        instruction="Do 5 rounds of longer-exhale breathing (inhale 4s, exhale 6-8s).",
        why="Longer exhales increase parasympathetic activity and lower acute stress arousal.",
        tags=["stress", "stressed", "anxiety", "anxious", "nervous", "panic", "worried",
              "worry", "overwhelm", "overwhelmed", "tense", "uneasy"],
    ),
    Action(
        instruction="Name two emotions out loud, then add: 'it makes sense I feel this way'.",
        why="Affect labeling is associated with reduced amygdala reactivity and better regulation.",
        tags=["anger", "angry", "mad", "frustrated", "sad", "sadness", "hurt", "upset",
              "family", "conflict", "argument"],
    ),
    Action(
        instruction="Press both feet into the floor for 30 seconds, then relax your shoulders slowly.",
        why="Somatic grounding shifts attention to present sensory input and reduces rumination.",
        tags=["overthinking", "rumination", "ruminating", "dissociation", "racing thoughts",
              "can't stop thinking", "spiraling"],
    ),
    Action(
        instruction="Complete one two-minute task now (water, short walk, or tidy one small surface).",
        why="Behavioral activation improves mood through small, successful actions.",
        tags=["stuck", "depressed", "low energy", "procrastination", "tired", "exhausted",
              "unmotivated", "numb"],
    ),
    Action(
        instruction="Send one honest text to a trusted person asking for 5 minutes of presence.",
        why="Social co-regulation can reduce stress load and improve emotional recovery.",
        tags=["lonely", "loneliness", "isolated", "alone", "no one understands", "disconnected"],
    ),
    Action(
        instruction="Write: 'I am having the thought that ___' and read it once slowly.",
        why="Cognitive defusion reduces over-identification with distressing thoughts.",
        tags=["self-criticism", "self-critical", "failure", "failing", "worthless",
              "not good enough", "inadequate"],
    ),
    Action(
        instruction="Savor it for 20 seconds: name exactly what feels good right now and where you notice it in your body.",
        why="Deliberately dwelling on positive moments (savoring) is linked to more durable gains in wellbeing than the positive event alone.",
        tags=["great", "happy", "good", "joy", "joyful", "excited", "grateful",
              "proud", "relieved", "content", "peaceful", "calm"],
    ),
    Action(
        instruction="Set a 10-minute timer and do only the smallest next step of what feels urgent -- not the whole thing.",
        why="Breaking a task into a small, time-boxed step reduces the anticipatory anxiety that keeps you from starting.",
        tags=["busy", "no time", "too much to do", "deadline", "pressure", "rushed"],
    ),
]


def _stable_hash(text: str) -> int:
    """A deterministic hash. Not using Python's built-in hash() because its result
    isn't stable across processes (affected by PYTHONHASHSEED randomization), which
    would cause the same input to select different actions across test runs, making
    debugging harder.
    """
    h = 0
    for ch in text:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h


def pick_actions(user_message: str, top_n: int = 2) -> List[Action]:
    lower = user_message.lower()

    scored = []
    for action in ACTION_LIBRARY:
        score = sum(1 for tag in action.tags if tag in lower)
        scored.append((score, action))
    scored.sort(key=lambda x: x[0], reverse=True)

    matched = [action for score, action in scored if score > 0][:top_n]
    if len(matched) == top_n:
        return matched

    # If matching didn't reach top_n, fill the rest deterministically via hash,
    # guaranteeing that every input returns enough action suggestions
    h = _stable_hash(user_message)
    fallback_order = [ACTION_LIBRARY[(h + i) % len(ACTION_LIBRARY)] for i in range(len(ACTION_LIBRARY))]

    result = list(matched)
    for action in fallback_order:
        if action not in result:
            result.append(action)
        if len(result) == top_n:
            break
    return result
