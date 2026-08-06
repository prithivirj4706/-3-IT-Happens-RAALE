# UI/UX Design Brief

| Field | Value |
| --- | --- |
| **Document** | `04-uiux-design-brief.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | `01-prd.md`, `03-app-flow.md` |

---

## 1. Purpose

The UI is worth **5 of 100 marks**. It must work end to end and it must not lie. Nothing
else about it is worth an hour.

This brief exists so that the 5 marks are earned in twenty-five minutes and so that the
interface does not undermine the 10 marks for model honesty by rendering an ungrounded
guess as if it were a confident answer.

Guiding line from the handout: *"A working ugly UI beats a broken pretty one."*

## 2. Scope

**In scope** — layout, component inventory, the three score states, the honesty ribbon,
progress feedback, error presentation, empty states, accessibility floor, and the CSS
token set.

**Out of scope** — a design system, a component library, animation, dark mode, mobile
layouts beyond "does not break", branding, and any build step. No npm, no bundler, no
framework.

## 3. Definitions

| Term | Meaning |
| --- | --- |
| **Honesty ribbon** | The persistent bar carrying model version, readiness and held-out metrics. |
| **Score card** | The component rendering one `/predict` response. Has exactly three visual states. |
| **Evidence strip** | The neighbour row — the recommendation surface made visible. |
| **Uncommitted estimate** | How an ungrounded probability is rendered: present, legible, visibly not a verdict. |

## 4. Design principles

1. **Honesty is a visual property, not a text property.** If "0.71 — trending" and
   "0.48 — uncertain" share a treatment, the interface is lying whatever the copy says.
2. **A number never appears without its provenance.** Model version and held-out metrics
   are adjacent to every score. This is `01-prd.md §5.2` rule 1, enforced in layout.
3. **Show what the server received.** The preview panel exists because the difference
   between typed and parsed is where demos die.
4. **Progress is real or it is absent.** A bar driven by real row counts, or plain text.
   Never a spinner implying knowledge we do not have.
5. **Disabled states explain themselves.** A greyed button always carries the reason.
6. **No dependency the venue wifi can break.** No CDN fonts, no CDN CSS, no analytics.
   System font stack, one hand-written stylesheet.

## 5. Layout

Single page, single column, max-width 960 px, centred. Desktop-first; it stacks on narrow
viewports without a media query beyond `max-width: 100%`.

```
┌──────────────────────────────────────────────────────────────────────┐
│ P0  HONESTY RIBBON                                                   │
│ ● Ready   model rf_v3   PR-AUC 0.41 (base 0.08)   ROC-AUC 0.78       │
│           P 0.34 · R 0.62 · F1 0.44   threshold 0.31   held-out test │
├──────────────────────────────────────────────────────────────────────┤
│ P1  SCORE CONTENT                                                    │
│ ┌─ form ──────────────────────────┐ ┌─ preview ────────────────────┐ │
│ │ Title        [_______________]  │ │ what the server will receive │ │
│ │ Genre        [Thriller ▾][+]    │ │ {                            │ │
│ │ Duration     [ 24 ] minutes     │ │   "title": "Midnight Run",   │ │
│ │ Upload time  [2026-08-06T18:30] │ │   "genre": "Thriller",       │ │
│ │ Language     [en ▾]             │ │   "duration_minutes": 24,    │ │
│ │ Tags         [suspense ×][indie×]│ │   ...                        │ │
│ │              [ Score content ]  │ │ }                            │ │
│ └─────────────────────────────────┘ └──────────────────────────────┘ │
│ ┌─ SCORE CARD ───────────────────────────────────────────────────┐   │
│ │  0.71                                                          │   │
│ │  ████████████████████░░░░░░░░  threshold ▲ 0.31                │   │
│ │  LIKELY TO TREND            grounded ✓    model rf_v3          │   │
│ │  Because:  genre=Thriller · upload_hour=18 · tag_count=3       │   │
│ └────────────────────────────────────────────────────────────────┘   │
├──────────────────────────────────────────────────────────────────────┤
│ P3  EVIDENCE — 10 most similar items in the training set             │
│  62% of them trended · closest match 0.41                            │
│  [Night Shift ✓ .41][The Long Drive ✗ .38][Red Line ✓ .36] …         │
├──────────────────────────────────────────────────────────────────────┤
│ P2  TRAIN A MODEL                                                    │
│  [ Choose CSV… ] train.csv (5,000 rows)      [ Start training ]      │
│  ███████████████████░░░░░░  3,204 / 5,000 · 4 failed · fitting…      │
│  ▸ 4 rows failed — show reasons                                      │
└──────────────────────────────────────────────────────────────────────┘
```

## 6. Components

### 6.1 P0 — Honesty ribbon

Sticky, always visible. Four regions: state dot + label, model version, metric chips,
provenance caption (`held-out test · n=750`).

| Health | Dot | Label | Metrics |
| --- | --- | --- | --- |
| `ok` | green | Ready | full chip set |
| `degraded / metrics_below_gate` | amber | Below quality bar | chips shown, greyed, with the failing bar named |
| `degraded / no_model_loaded` | grey | No model trained yet | "—", plus "Train one below ↓" |
| `degraded / model_load_failed` | red | Model failed to load | "—", plus the reason |
| network error | red | Cannot reach API | "—" |

Accuracy is **not** a chip. PR-AUC leads and the positive base rate sits immediately
beside it, because "PR-AUC 0.41" is meaningless without "base rate 0.08". This is
`01-prd.md §5.2` rule 3 rendered in layout.

### 6.2 P1 — Form and preview

| Field | Control | Notes |
| --- | --- | --- |
| `title` | text | required |
| `genre` | select of known values + free-text "other" | The free-text path is how a judge reaches the ungrounded case. It must be reachable. |
| `duration_minutes` | number, min 1 | |
| `upload_time` | `datetime-local` + a UTC hint | Serialised to ISO-8601 with `Z` |
| `language` | select of known values + free text | |
| `tags` | chip input, Enter to add | |

**Known values** come from `GET /metrics` (the fitted vocabularies), not from a hardcoded
list. A hardcoded dropdown would make an unseen category unreachable through the UI and
quietly hide the honesty behaviour that carries 10 marks.

**Preview** re-renders the exact request JSON on every keystroke, from the same object
that will be `POST`ed — not a re-derivation. There is no scenario where preview and
request can disagree.

**Submit is disabled when `/health` is not ok**, with the reason inline beneath the button.

### 6.3 The three score states — the most important component

| State | Condition | Accent | Headline | Probability | Sub-line |
| --- | --- | --- | --- | --- | --- |
| **Grounded, above threshold** | `grounded && p >= t` | green | **LIKELY TO TREND** | large, solid | `grounded ✓ · model rf_v3` |
| **Grounded, below threshold** | `grounded && p < t` | slate | **UNLIKELY TO TREND** | large, solid | `grounded ✓ · model rf_v3` |
| **Ungrounded** | `!grounded` | amber, dashed border | **NOT ENOUGH SIGNAL** | smaller, muted, prefixed `≈`, labelled "uncommitted estimate" | the human `detail` string, verbatim |

Non-negotiable distinctions:

- Ungrounded uses a **dashed** border and a **hatched** probability bar. Colour alone is
  not the differentiator — a colour-blind judge and a greyscale projector must both see it.
- Ungrounded **never** shows the words "trending" or "not trending" as a verdict.
- Ungrounded **still shows the probability**. Hiding it would be its own dishonesty; what
  changes is that it is visibly not a commitment.
- The threshold marker is drawn on the bar in all three states, so the number has a
  reference point.

```
grounded, above          grounded, below           ungrounded
┌──────────────────┐     ┌──────────────────┐      ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─┐
│ 0.71             │     │ 0.12             │      ╎ ≈ 0.48           ╎
│ ████████▓░░ ▲    │     │ ██░░░░░░░░░ ▲    │      ╎ ▨▨▨▨▨▨░░░░░ ▲    ╎
│ LIKELY TO TREND  │     │ UNLIKELY TO TREND│      ╎ NOT ENOUGH SIGNAL╎
│ grounded ✓ rf_v3 │     │ grounded ✓ rf_v3 │      ╎ genre 'Mumblecore'╎
└──────────────────┘     └──────────────────┘      ╎ unseen in training╎
                                                   └ ─ ─ ─ ─ ─ ─ ─ ─ ─┘
```

**"Because:" line.** `top_features` rendered as plain chips. Copy is *"Because:"*, never
*"This will trend because:"* — the first describes the model's weighting, the second
claims causation the model cannot support (`01-prd.md §2`, out of scope).

### 6.4 P3 — Evidence strip

Horizontal scroller of up to 10 neighbour cards: title, similarity (2 dp), and a
trended/not badge (✓ / ✗ with distinct shapes as well as colours). Header line:
*"62% of the 10 most similar training items trended · closest match 0.41"*.

When `max_similarity < MIN_NEIGHBOUR_SIM`, the strip is replaced by:
*"Nothing in the training set is much like this."* — which is the same fact that made the
score ungrounded, stated in human terms. The user should be able to see *why* the model
abstained without reading the JSON.

### 6.5 P2 — Train panel

- File input; on selection show filename and a client-side row count.
- **Start training** → `POST /train` → progress bar appears immediately at 0.
- Bar fill = `(rows_processed + rows_failed) / rows_total`. Caption =
  `3,204 / 5,000 · 4 failed · fitting encoders…` from the real `phase` field.
- Failures: a collapsed disclosure *"▸ 4 rows failed — show reasons"* listing row index
  and reason. Visible, not buried; handout §6.5 marks honest failure counts.
- Terminal states:
  - `complete + promoted` → green "Model v2 promoted", ribbon refreshes, P1 enables.
  - `complete + not promoted` → amber "Trained, but below the quality bar" plus which bar
    failed and by how much. The previous model keeps serving and the card says so.
  - `failed` → red with the `reason`, and the row-error list if any.

**Never an indeterminate spinner while real counts are available.** Handout stretch goal
7.2 names this explicitly.

### 6.6 Empty and error states

| Situation | Presentation |
| --- | --- |
| No model yet | P1 disabled with reason; P2 highlighted; ribbon grey. Not an error — an onboarding step. |
| No score yet | Score card slot shows a dashed placeholder: "Submit metadata to get a score." |
| API unreachable | Full-width red bar, "Cannot reach the API at `<base>`", retry button. Polling stops after 3 consecutive failures with a visible message. |
| 422 validation | Inline error under each named field, from the `fields` map. No alert dialogs. |
| 500 | The `request_id` shown, with "this has been logged". Never a raw traceback. |

## 7. Visual tokens

```css
:root {
  --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;

  --bg:        #0f1115;
  --surface:   #171a21;
  --surface-2: #1f242e;
  --border:    #2a303c;
  --text:      #e6e8ec;
  --text-dim:  #9aa3b2;

  --ok:        #35c07a;   /* grounded, above threshold */
  --neutral:   #7b8494;   /* grounded, below threshold */
  --warn:      #e0a33e;   /* ungrounded */
  --bad:       #e0553e;   /* errors */

  --radius: 8px;
  --gap: 12px;
}
```

Dark by default — it reads better on a projector and on the venue's screens. One
stylesheet, `ui/style.css`, no preprocessor. Semantic tokens (`--ok`, `--warn`) rather
than colour names, so a contrast fix is one line.

## 8. Accessibility floor

Not a stretch goal — most of this is one attribute and it protects the honesty design.

- Every input has a real `<label for>`. No placeholder-as-label.
- The score card is `role="status" aria-live="polite"` so a new result is announced.
- The three score states differ in **shape and text**, not colour alone (§6.3).
- Trended/not badges use ✓/✗ glyphs, not colour alone.
- Visible focus ring on every interactive element; never `outline: none`.
- Full keyboard path: tab through the form, Enter to submit, Enter to add a tag.
- Body text ≥ 14 px; contrast ≥ 4.5:1 against `--bg` for all tokens above.
- The progress bar is a `<progress>` with `aria-valuetext` carrying the row counts.

## 9. Decisions

> **Decision (U-1):** Hand-written HTML + CSS + vanilla JS served by nginx. No framework,
> no build step.
> **Options considered:** React + Vite, Streamlit (as in the reference repository), Alpine.js.
> **Chosen because:** the UI is 5 marks and roughly 25 minutes. A build step introduces
> `node_modules`, a second toolchain, a larger image and a class of build failures with no
> corresponding marks. nginx-alpine serving three static files is a ~20 MB image and cannot
> fail to compile at 7:20.
> **Cost accepted:** manual DOM updates and no component reuse.
> **Would revisit if:** the UI were graded on interaction depth.

> **Decision (U-2):** Ungrounded results still display the probability.
> **Options considered:** hide the number entirely; show "—"; show it greyed with no marker.
> **Chosen because:** hiding the model's actual output is a different dishonesty from
> overclaiming it. The reader deserves both the number and the reason it is not a
> commitment. The dashed border, hatched bar, `≈` prefix and the literal words
> "uncommitted estimate" carry the distinction.
> **Cost accepted:** a hurried reader could screenshot the number without the frame.
> **Would revisit if:** user testing showed the number being quoted out of context.

> **Decision (U-3):** Genre and language are selects populated from the fitted vocabulary,
> **plus** a free-text escape hatch.
> **Options considered:** free text only; select only.
> **Chosen because:** select-only makes an unseen category unreachable through the UI,
> which would hide the ungrounded path — the exact behaviour worth 10 marks. Free-text-only
> makes every ordinary submission a typo risk. Both paths must exist.
> **Cost accepted:** slightly more form code and one extra `/metrics` field.
> **Would revisit if:** the vocabulary grew past a usable dropdown length.

## 10. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q13 | Does the evidence strip ship at G5, or is it the first thing cut if we are behind? Proposal: first cut. | D | 7:00 |
| Q14 | Show the full precision–recall curve in P0, or just the chips? Proposal: chips; curve lives in `REPORT.md`. | D | 6:45 |
| Q15 | Client-side row counting on large CSVs — count, or trust `rows_received` from the 202? Proposal: trust the 202. | D | 6:15 |

## 11. Acceptance criteria

- [ ] A user can complete submit → preview → score entirely in the browser (FR-23).
- [ ] Model version and held-out metrics are visible on screen with every score (FR-24).
- [ ] The three score states are distinguishable in greyscale and by screen reader (FR-25).
- [ ] Selecting a genre never seen in training produces the amber ungrounded card with a human reason.
- [ ] The training bar moves with real row counts and shows failures (FR-27).
- [ ] With no model trained, P1 is disabled and states why.
- [ ] Zero external network requests from the UI other than to the API — verified in devtools.
- [ ] Keyboard-only operation completes the full score flow.
- [ ] UI image under 30 MB.

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial brief, pre-build |
