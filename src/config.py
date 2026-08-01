"""Global configuration. Defaults are enough to get the pipeline running -- when
switching to your own real data, DATA_PATH is the main thing to change."""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()  # if a .env file exists at the project root, automatically load its variables into the environment
except ImportError:
    pass  # fine if python-dotenv isn't installed -- falls back to requiring you to export env vars yourself

# ------------------------------------------------------------------
# Data source: defaults to data/quotes_real.jsonl (180 entries, 15 books x 12 each --
# 5 books paraphrased from real personal reading notes, 10 books original reflections;
# none of it is verbatim book text). This dataset is intentionally published with the
# repo (no longer excluded via .gitignore).
# data/quotes_placeholder.jsonl (12 fake placeholder entries) is still around as a
# minimal runnable example; switch to it via the SOLACE_DATA_PATH environment
# variable if needed. If the default path's file doesn't exist for some reason (e.g.
# manually deleted), chatbot.py automatically falls back to the placeholder data
# instead of raising an error.
# ------------------------------------------------------------------
DATA_PATH = os.getenv("SOLACE_DATA_PATH", "data/quotes_real.jsonl")

# ------------------------------------------------------------------
# Embedding backend: "sentence_transformer" (default -- semantic understanding is
#                     this project's whole point; requires torch, downloads ~470MB
#                     of model weights on first run)
#                   "tfidf" (lightweight, no torch required, only meant for offline
#                     development/CI testing where there's no network or compute
#                     budget to install deep learning libraries -- only catches
#                     literal overlap, not representative of the product's real
#                     behavior)
# ------------------------------------------------------------------
EMBEDDING_BACKEND = os.getenv("SOLACE_EMBEDDING_BACKEND", "sentence_transformer")
# Measured BAAI/bge-m3's local cache at 4.6GB (two revisions, 2.27GB each) -- too
# heavy for a machine with limited storage, switched back to this lighter model
# (~470MB download).
SENTENCE_TRANSFORMER_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# ------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------
TOP_K = 3                 # how many candidate quotes to return each time
MIN_SIMILARITY = 0.05      # below this similarity, treat it as "no good match found"

# ------------------------------------------------------------------
# Index cache (precomputed embedding matrix, avoids recomputing on every startup)
# ------------------------------------------------------------------
INDEX_CACHE_DIR = "index_cache"

# ------------------------------------------------------------------
# Intro message: tells the user what kind of knowledge these reflections/suggestions
# draw on. After verifying what the 15 books actually are, it turned out not all of
# them are psychology/neuroscience works (some are philosophy, spiritual traditions,
# literature) -- so this wording is deliberately broader and accurate, rather than
# making an unsupportable "pure science" claim.
# ------------------------------------------------------------------
INTRO_MESSAGE = (
    "These reflections draw on psychology and neuroscience research, as well as "
    "wisdom from philosophy, spiritual traditions, and literature."
)

# ------------------------------------------------------------------
# Safety layer: the message shown when the crisis keyword detector triggers.
# Defaults to US resources (988) to match gentle-companion's original choice, since
# this is now an English-facing deployment. IMPORTANT: verify and localize this for
# wherever your actual users are -- do not assume 988 is reachable/appropriate for
# every English-speaking user (e.g. UK/Ireland users should be pointed to Samaritans
# at 116 123, other countries have their own national lines). If you know your users
# are mainly in mainland China, switch this back to the 12356 national hotline.
# ------------------------------------------------------------------
CRISIS_RESOURCE_MESSAGE = (
    "I noticed something in what you said that genuinely worries me. This tool can't "
    "replace professional help, but you don't have to carry this alone.\n"
    "  - If you're in the US, you can call or text 988 (Suicide & Crisis Lifeline, 24/7).\n"
    "  - If you're in the UK or Ireland, you can call Samaritans at 116 123 (24/7).\n"
    "  - In an emergency, please contact your local emergency services.\n"
    "If you're elsewhere, please search for your local crisis line, or reach out to "
    "someone you trust. If you're open to it, you can tell me more -- I'm here."
)

# ------------------------------------------------------------------
# Generation layer: uses the Claude API to organize retrieved quotes + action
# suggestions into a more natural, integrated reply. When ANTHROPIC_API_KEY isn't
# configured, the anthropic package isn't installed, or the API call fails / returns
# content that doesn't match the expected structure, it automatically falls back to
# the template version in src/generation.py, guaranteeing output in every case --
# the same fallback approach used in gentle-companion/src/lib/ai.ts.
# ------------------------------------------------------------------
GENERATION_ENABLED = os.getenv("SOLACE_GENERATION_ENABLED", "true").lower() == "true"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")  # no default -- None if not configured, which triggers the fallback
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

# How many action suggestions to pick per reply (corresponds to ACTION_LIBRARY in src/actions.py)
N_ACTIONS = 2
