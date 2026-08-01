# Solace 🌿 -- comfort drawn from books

Tell it how you're feeling, and the system finds the most relevant passages from a
set of personal-growth/self-help books, then organizes them into a reply that
combines empathy, book wisdom, and concrete action suggestions.

## What this is, and isn't

This is **not** a conversational model trained from scratch that "talks". Actually
training a Transformer that can hold a natural conversation needs hundreds of billions
to trillions of words of training data and enormous compute -- not something an
individual project can do, and the result would likely underperform existing models
anyway.

This **is** a Retrieval-Augmented Generation (RAG) system: similarity search first
finds the quotes most relevant to the user's mood (faithful to the text you provided,
never invented, never misattributed), then hands those quotes plus a library of
evidence-based action suggestions to the Claude API, which organizes them into a more
natural, complete reply. **The generation step is only responsible for phrasing
already-verified content more naturally -- it is not responsible for inventing new
content out of nowhere.** If no API key is configured, or the API call fails, it
automatically falls back to a template-based version with the same structure, just
not phrased live by Claude.

This "retrieval + action suggestions + generation (with fallback)" design was ported
from the approach you had already validated in your earlier
`code_healing/gentle-companion` project.

## Architecture

```
User's mood description
      |
      v
 Safety check (src/safety.py) -- self-harm/suicide language detected -> return crisis
      | resources, skip everything below
      | normal
      v
 Embedding (src/embedding_backend.py) -- turns both the mood description and the quote
   library into vectors
   |-- sentence_transformer (default): semantic embedding, recognizes expressions that
   |     mean the same thing in different words -- this is what sets solace apart from
   |     a pure keyword-matching approach; needs torch, downloads ~470MB on first run
   `-- tfidf: lightweight, no model download, only catches literal word overlap;
         recommended only where installing torch isn't practical (e.g. offline dev/CI),
         does not represent the product's real-world quality
      |
      v
 Retrieval (src/retrieval.py) -- cosine similarity finds the most relevant top-K quotes
      |
      v
 Action suggestions (src/actions.py) -- matches 2 evidence-based micro-actions by
   keyword tag (breathing exercise / naming emotions / somatic grounding, etc.; falls
   back to a deterministic rule if no tags match)
      |
      v
 Generation (src/generation.py) -- hands the quotes + actions to the Claude API to
   organize into a full reply
   |-- ANTHROPIC_API_KEY present: calls the Claude API, outputs "empathy + Reflection
   |     wisdom + Action for this moment"
   `-- no key / call fails / malformed output: falls back to the template version,
         same structure
      |
      v
 Final reply (+ retrieval sources, for the UI to show citations)
```

`learning/mini_transformer_encoder.py` is a standalone teaching script that
hand-implements a mini Transformer encoder from scratch (multi-head self-attention,
positional encoding, and residual connections are all written as manual matrix
operations, not calls to the built-in `nn.MultiheadAttention`), trained on a masked
character-prediction task over the quote text, used to verify that you actually
understand the "embedding + self-attention + backpropagation" mechanism by
implementing it yourself. **This script is not part of the product pipeline above** --
it's purely for learning, and has nothing to do with whether the Claude API is
configured.

## ⚠️ On copyright -- no verbatim book excerpts, real or placeholder

`data/quotes_placeholder.jsonl` is entirely placeholder test text (things like "this
is a placeholder text, used to verify the retrieval pipeline"), not a quotation from
any real book. It ships with the repo as a minimal example dataset.

`data/quotes_real.jsonl` (180 entries, 15 books x 12 each) is the default dataset and
is included in this public repo. Importantly, **none of it is copied verbatim from the
source books**: for 5 of the 15 books, the entries were written by paraphrasing ideas
from the repo owner's own personal reading notes into original English sentences that
are not a copy of the book's actual wording; for the other 10 books, the entries are
entirely original reflections inspired by each book's publicly known themes, not
excerpts from the books themselves. `data/book_sources.md` lists the full set of 15
books (merged and de-duplicated from gentle-companion + the original solace book list)
with suggested `themes` tags, and itself contains no real book excerpts either -- it's
a planning reference only.

If you'd rather use your own curated real quotes instead of the ones shipped here:

1. From books you legally own (your own ebooks/physical copies), manually select the
   passages you genuinely want to use to comfort users -- not whole chapters, small,
   carefully chosen excerpts you've confirmed aren't taken out of context. Verbatim
   excerpts carry more copyright exposure than paraphrased reflections, so if you plan
   to publish your fork, consider paraphrasing rather than copying directly.
2. Save them in the same format as `data/quotes_real.jsonl` (one JSON object per line,
   fields `id`/`book`/`author`/`text`/`themes`), replacing or adding to that file.
3. Point to a different file at runtime via an environment variable if you'd rather
   keep your own version private: `export SOLACE_DATA_PATH=data/your_own_file.jsonl`
   (add that filename to `.gitignore` if you don't want it committed).

## Install & run

```bash
pip install -r requirements.txt

# Configure a Claude API key to get real generation; it also runs fine without one
# (falls back to the template version automatically)
export ANTHROPIC_API_KEY=sk-ant-...

# Command-line version, defaults to the semantic embedding backend (downloads a
# ~470MB model on first run)
python -m src.cli

# If you don't have torch installed / can't download the model yet, temporarily
# switch to the lightweight TF-IDF backend (only for testing the pipeline, doesn't
# represent real quality)
python -m src.cli --backend tfidf

# Web version
streamlit run web_app.py
```

Run tests (no torch needed, no real Claude API calls -- uses the TF-IDF backend +
template fallback path to verify engineering logic):

```bash
pytest tests/ -v
```

If you already have `ANTHROPIC_API_KEY` set in your local shell, the test code
explicitly clears it before running (see `monkeypatch.delenv` in
`tests/test_retrieval.py`), to avoid pytest accidentally triggering real, paid API
calls.

## About the generation layer (src/generation.py)

The `ANTHROPIC_MODEL` environment variable lets you specify which Claude model to use;
it defaults to `claude-sonnet-5` if unset. To temporarily turn off generation and use
pure retrieval mode, set `SOLACE_GENERATION_ENABLED=false`.

The prompt explicitly instructs Claude to "organize the response based on the
provided quotes, don't invent content that isn't in the quotes" and "use the action
suggestions exactly as given, don't rewrite them" -- this preserves RAG's original
"faithful content, no invention" property even after adding a generation layer. If
Claude's output doesn't follow this structure (e.g. missing a required section), the
code automatically treats it as non-compliant and falls back to the template, rather
than showing the malformed output to the user.

## About the safety layer

`src/safety.py` uses keyword matching to detect self-harm/suicide-related language;
when triggered, it doesn't return a quote, but instead points the user to
professional resources (defaults to US resources, 988, since this is now an
English-facing deployment).

**This is only an MVP-level safety net, not a reliable clinical risk assessment** --
keyword matching easily misses indirect phrasing, and can also produce false
positives (e.g. mentioning related words while discussing a movie plot). If you
release this tool to real users, we recommend replacing `CRISIS_RESOURCE_MESSAGE` in
`src/config.py` with local resource information you've verified yourself and that is
actually appropriate for your target user population, and consider expanding the
keyword list or introducing a more reliable risk-detection method.

## Known limitations / possible next steps

- The TF-IDF backend only catches literal word overlap -- phrasing that means the same
  thing in different words is largely invisible to it. This backend should only be
  used where installing torch isn't practical; the default `sentence_transformer`
  backend is what the product should actually use.
- Currently single-turn (no conversation memory). To support "the user has said
  several things across turns, and the model remembers what was discussed earlier",
  you'd need extra handling for conversation history (e.g. passing prior turns into
  the Claude API's `messages` parameter).
- The generation layer calls a paid API; once usage grows, keep an eye on call volume
  and cost. `SOLACE_GENERATION_ENABLED=false` can turn it off any time in favor of the
  free, pure-retrieval mode.
- The prompt asks Claude not to invent content beyond the quotes, and to use action
  suggestions verbatim, but this is only an "instruction", not a hard constraint --
  strictly speaking, there's always a small chance the generation model deviates.
  `_is_structured()` only confirms the output format is correct, not that the content
  is faithful; for long-term use, periodic manual spot-checks of generated output are
  recommended.
- Once the quote library grows large (thousands of entries), `scripts/build_index.py`
  can precompute and cache embeddings, avoiding recomputation on every startup.
- The action library in `src/actions.py` currently only has 6 entries, covering a
  limited range of emotional categories -- you can expand it further using the
  categories already written in `code_healing/gentle-companion` or
  `week1_empathy_bot.py`.
