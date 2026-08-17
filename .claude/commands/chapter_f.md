---
name: chapter-forge
description: >
  Turn a dense learning resource — research paper, blog post, video transcript, lecture, or
  competition write-up — into a single rigorous, self-contained study CHAPTER: organized sections,
  exact formulas, short verbatim quotes only where the precise wording carries the meaning, a plain
  + mathematical re-explanation of every idea, interspersed "rethink" questions, MCQs, and
  short-answer questions, all with worked answers and explanations. Built to NOT miss any
  load-bearing insight while cutting jargon, and to CONNECT chapters across a topic via a running
  course map. Use whenever the user wants to distill a paper/blog/video into study notes or a
  "chapter," build exam-style review material, deeply learn from a resource without losing key
  insights, or stitch multiple resources into connected learning material. Trigger it even when the
  user just says "make a chapter from this," "help me really learn this paper," or "I keep losing
  the insights across all these links."
---

# Chapter Forge

Convert one source at a time into a study chapter that loses no important insight, keeps the math
exact, quotes sparingly but precisely, and links into a growing body of connected chapters.

The reader is a capable learner (knows the broad field) who is new to the specific topic and is
drowning in scattered, jargon-heavy resources. They want the *signal* — definitions, mechanisms,
formulas, results, intuitions, caveats — with the *noise* removed, and they want to be forced to
actively think, not passively read.

## Core principles (read these first — they govern every decision)

1. **Cut words, never cut ideas.** Filler, hedging, name-dropping, and restatement get removed.
   Every genuine insight survives. If you cut something that carries meaning, you have failed.
2. **Fidelity on the load-bearing parts.** Reproduce formulas, notation, and numerical results
   *exactly*. Preserve the source's exact wording *only* for short, load-bearing fragments — a
   formal definition, a term of art, a precise claim where paraphrase would lose meaning — as a
   short quote (aim ≤25 words) with attribution. Distill everything else into your own tight prose.
   Never reproduce whole paragraphs or sections verbatim; that is neither learning nor allowed.
3. **Every idea gets two registers.** State each concept precisely, then immediately re-explain it
   in plain language and, wherever possible, in explicit mathematical language (define every symbol,
   read the formula aloud in words). The plain + math re-explanation is yours, not the source's.
4. **Force active recall.** Interleave questions that make the reader *use* the concept, not look it
   up. A chapter the reader can skim without thinking has failed its job.
5. **Connect, don't isolate.** Each chapter links backward and forward in a running course map. This
   is the whole point: scattered resources must compound into one structure.
6. **Fill gaps for wholeness — but fence them off.** When the source leans on an off-domain term or
   assumed background that a learner needs in order to follow the chapter, look it up with web search
   and add a *short* external gloss. Never leave a load-bearing term unexplained. But never blur this
   borrowed context with the source's own claims — external glosses are visibly marked and cited, so
   the source's argument stays clean and the reader always knows what came from where. Search to
   *unblock understanding*, not to pad: if a term isn't needed for the chapter to stand on its own,
   don't chase it.

## The process (follow in order; do not skip the verification pass)

**Output location.** Write every chapter into a `chapters/` folder as
`chapters/chapter-{NN}-{slug}.md` (zero-padded number, short kebab-case slug from the title, e.g.
`chapters/chapter-03-minimum-bayes-risk.md`). The running course map lives alongside them at
`chapters/course-map.md`. Create the `chapters/` folder if it doesn't exist.

### Step 1 — Ingest the source fully
Read the entire resource before writing anything. For a PDF/paper, read it end to end (use the pdf
or pdf-reading skill if the content isn't already in context). For a blog or web page, fetch and
read it. For a **video**, work from the transcript; keep timestamps for anything you'll reference.
Identify: what type of resource, its single core question, and its intended takeaway. While reading,
also flag any **off-domain or assumed-knowledge terms** — things the source uses without defining
that a learner would need explained for the chapter to stand on its own. These are the candidates for
external glosses in Step 4.

### Step 2 — Build the insight inventory (the anti-omission mechanism)
Before drafting, enumerate — as a plain checklist — *every distinct load-bearing item* in the
source: each definition, mechanism, formula, key result/number, assumption, caveat, failure mode,
and non-obvious intuition. This list is your contract. Nothing on it may silently disappear. Things
NOT on it (boilerplate, related-work tours, acknowledgements, marketing, repetition) are what you're
allowed to cut. Keep this inventory; you will check against it in Step 5.

### Step 3 — Triage core vs. cuttable
For each piece of the source, classify:
- **Core (keep):** definitions, the mechanism/algorithm, formulas, results and the numbers behind
  them, stated assumptions, caveats and limitations, failure modes, and any intuition that changes
  how you'd think or act.
- **Cuttable (remove):** narrative throat-clearing, exhaustive related-work name-dropping, hedging
  language, repeated restatement, self-promotion, and procedural detail that doesn't change
  understanding. When you cut something a careful reader *might* expect to see, note it in the ledger
  (Step 6) with a one-line reason, so the reader can veto.

### Step 4 — Draft the chapter
Write using the **Chapter Template** below. For every core idea: precise statement (short attributed
quote only if the wording is load-bearing) → plain-language gloss → mathematical gloss with a symbol
glossary and an "in words" reading of each formula → why it matters. Place one **⟲ Rethink**
question at the end of each section.

For each off-domain term flagged in Step 1 that genuinely blocks understanding, run a web search,
then add a brief **↗ Context (external)** note right where the term first appears — two or three
sentences, in your own words, with the source link. This is scaffolding, not a new section: keep it
short and clearly separated from the resource's own content so the source's claims stay unmuddied.
If a flagged term turns out not to be load-bearing for the chapter, drop it rather than gloss it.

### Step 5 — Verification pass (do not skip)
Re-open the insight inventory from Step 2. For each item, confirm it appears in the chapter and mark
where (which section). Any item not present must either be added or moved to the "deliberately cut"
part of the ledger with a reason. Then re-read the chapter once as the learner: is anything precise
in the source now vague or wrong in your gloss? Fix it. Exact formulas and numbers: re-check against
the source character by character.

### Step 6 — Write the insight ledger
A short audit block at the end proving completeness: every inventory item → its section, plus the
short list of things you deliberately cut and why. This is what lets the reader trust the chapter.

### Step 7 — Connect it (update the course map)
Read `chapters/course-map.md` if it exists, add this chapter's concepts, and note how they relate to
existing ones. If it doesn't exist, create it there. Fill in the chapter's **Connects
to** header (builds-on / feeds-into) using the map. When processing several resources, do them one
at a time (cramming causes missed insights), then add a final synthesis note to the map describing
how the new chapters interlock.

### Step 8 — Build the assessment
Write the MCQs and short-answer/derivation questions per the template. MCQ distractors must target
*real misconceptions* a learner of this topic would have, not filler. Every answer gets an
explanation of why it's right AND why the tempting wrong options are wrong.

## Chapter Template (use this exact structure)

```markdown
# Chapter {N}: {Concept Title}
*Source: {title} — {author/venue}, {type: paper | blog | video | lecture | write-up}, {link or citation}*

## Connects to
- **Builds on:** {prior chapters/concepts, or "foundational — start here"}
- **Feeds into:** {what later material this unlocks}
- **Why this resource matters:** {one or two sentences on its place in the overall learning arc}

## 0. The core question
{The single question this resource answers, in 1–2 sentences.}

## {i}. {Section title}
**Precise statement.** {The claim/definition. Use a short attributed quote — "…" ({author}, {loc}) —
ONLY if the exact wording is load-bearing; otherwise state it precisely in your own words.}
**In plain terms.** {Your distilled, jargon-free explanation.}
**In math.** {Formula(s), reproduced exactly.}
- where: {symbol} = {meaning}; … (define every symbol)
- reads as: {the formula spoken in words}
**Why it matters.** {The consequence / the insight / when it bites.}

↗ **Context (external):** {Only when an off-domain term needs it — a 2–3 sentence plain-language
explanation in your own words, with a source link. Omit when not needed.}

⟲ **Rethink:** {A question that forces the reader to re-derive, connect to a prior chapter, or reason
about an edge case — something you cannot answer by re-reading the line above.}

{repeat sections as needed}

## Insight ledger
*Completeness audit — every load-bearing item from the source, and where it landed.*
- ✓ {insight} → §{i}
- ✓ {insight} → §{i}
- ✂ Cut: {item} — {one-line reason it isn't load-bearing}

## Check yourself — MCQs
1. {question}
   - a) {option}  b) {option}  c) {option}  d) {option}
   - **Answer: {x}.** {Why x is correct, and why each distractor is tempting but wrong.}
{4–6 MCQs}

## Check yourself — Short answer & derivations
1. {question — prefer ones requiring a short derivation or a "why/when" judgment}
   - **Model answer:** {concise correct answer}
   - **Explanation:** {the reasoning, including the common mistake to avoid}
{3–5 questions}

## 60-second recall summary
{The entire chapter compressed to one paragraph, for spaced-repetition review.}
```

## Quality bar (check before delivering)

- **No idea lost:** every Step-2 inventory item is in the chapter or in the ledger with a reason.
- **Math exact:** formulas, notation, and numbers match the source precisely; every symbol defined.
- **Quotes minimal and precise:** verbatim text appears only where wording is load-bearing, is short,
  and is attributed. No verbatim paragraphs.
- **Two registers everywhere:** each concept has both a precise statement and a plain/math gloss.
- **Active recall present:** a ⟲ Rethink after each section, plus MCQs and short-answer with full
  explanations.
- **Connected:** the Connects-to header is filled and the course map is updated.
- **No unexplained off-domain term:** any term needed for the chapter to stand alone is either glossed
  from the source or carries a short, cited ↗ Context (external) note. External context is never
  mixed into the source's own claims.
- **Right place:** the chapter is saved as `chapters/chapter-{NN}-{slug}.md` and `chapters/course-map.md`
  is updated.
- **Jargon gone:** a motivated beginner in the field can read it start to finish without a glossary.

## Notes on inputs

- **Papers/PDFs:** read fully first; preserve equation numbers when referencing them.
- **Blogs/web:** strip navigation, ads, and comment cruft; keep the argument and any code/figures
  that carry meaning (describe figures in words).
- **Videos:** work from the transcript; cite timestamps for claims worth revisiting; spoken filler
  ("um", tangents, sponsor reads) is always cuttable.
- **Competition write-ups:** treat the *decision and its justification* as core (what they did and
  why it worked); treat leaderboard chatter as cuttable.