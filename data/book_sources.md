# Book source reference (merged from gentle-companion + solace's original book list)

This file **contains no real book excerpts**. It's just a reference list used when
selecting real quotes for `data/quotes_real.jsonl` -- book titles, authors, and
suggested `themes` tags (the tags are written based on each book's publicly known
themes/reputation, not quotes from the book itself).

Source labels: [G] = from gentle-companion's `src/lib/wisdom.ts`; [S] = from the
original solace book list; [G+S] = appears in both.

## Books both projects originally wanted to use

- **The Surrender Experiment** -- Michael A. Singer [G+S]
  Suggested themes: surrender, letting go, acceptance, control
- **Zero Limits** -- Joe Vitale & Ihaleakala Hew Len [G+S]
  Suggested themes: responsibility, clearing, inner peace, Ho'oponopono
- **Ayurvedic Healing** -- Michelle S. Fondin [G+S, author corrected per the original book list]
  ⚠️ The gentle-companion code had mistakenly attributed this to "Vasant Lad" -- corrected
  based on the original author information.
  Suggested themes: body/mind care, daily rhythm, sleep, digestion

## Only in gentle-companion, not in solace's original list

- **The Courage to Be Disliked** -- Ichiro Kishimi & Fumitake Koga [G]
  Suggested themes: separation of tasks, relationships, need for approval, boundaries
- **Maybe You Should Talk to Someone** -- Lori Gottlieb [G]
  Suggested themes: psychotherapy, being understood, vulnerability, loneliness
- **What Life Could Mean to You** -- Alfred Adler [G]
  Suggested themes: inferiority, belonging, meaning of life
- **Counselling for Toads** -- Robert de Board [G]
  Suggested themes: emotional patterns, family of origin, self-awareness, anger
- **The Untethered Soul** -- Michael A. Singer [G]
  (Note: a different book by the same author as The Surrender Experiment above -- don't confuse the two)
  Suggested themes: witness perspective, overthinking, inner freedom

## Only in solace's original list, not in gentle-companion

- **The Body Keeps the Score** -- Bessel van der Kolk [S, title kept as originally given, author corrected to reflect reality]
  Suggested themes: trauma, body memory, nervous system, emotional release
- **Thinking, Fast and Slow** -- Daniel Kahneman [S]
  Suggested themes: cognitive bias, decision-making, self-criticism (explains "why did I overthink that again" kinds of feelings)
- **Siddhartha** -- Hermann Hesse [S]
  Suggested themes: self-discovery, life stages, transformation, patience
- **Born to Flourish** -- Richard J. Davidson & Cortland Dahl [S, author verified via web search, 2026-08]
  Suggested themes: science meets ancient wisdom, wellbeing, transformation
  (Davidson is the founder of the Center for Healthy Minds at UW-Madison, a genuine
  affective-neuroscience/psychology background; Dahl combines wellbeing research with
  a background in Buddhist studies.)
- **The Book of Life** -- Jiddu Krishnamurti [S]
  Suggested themes: awareness, presence, the nature of the mind
- **Letting Go: The Pathway of Surrender** -- David R. Hawkins [S, author verified via web search, 2026-08]
  Suggested themes: emotional release, surrender, letting go
  (Hawkins was himself a psychiatrist, but this book's "levels of consciousness"
  theory is not empirical psychology/neuroscience recognized by mainstream science --
  it leans more toward the spiritual/consciousness-work category.)
- **The Alchemist** -- Paulo Coelho [S]
  Suggested themes: destiny, courage, pursuing dreams, uncertainty

## How to use this

When actually selecting real excerpts, append them to `data/quotes_real.jsonl` in
this format (one JSON object per line, following the same structure as
`data/quotes_placeholder.jsonl`):

```json
{"id": "real001", "book": "The Surrender Experiment", "author": "Michael A. Singer", "text": "(a passage you personally selected from the book, confirmed not to be taken out of context, or your own condensed paraphrase of it)", "themes": ["surrender", "letting go"]}
```

The `themes` field can use the suggested tags above directly, or you can define your
own after reading -- what's given here is just a starting point, not a mandatory
standard.
