# <Document Title>

| Field | Value |
| --- | --- |
| **Document** | `<NN-slug>.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 0.1 |
| **Status** | Draft / In review / Approved / Superseded |
| **Owner** | `<name>` |
| **Last updated** | `<YYYY-MM-DD>` |
| **Related documents** | `<links>` |

---

## 1. Purpose

One paragraph. What question does this document answer, and who reads it?

## 2. Scope

**In scope** — bullets.
**Out of scope** — bullets. Be explicit; an unstated exclusion reads as an oversight.

## 3. Definitions

| Term | Meaning |
| --- | --- |

## 4. Body

Numbered sections specific to the document type. Every claim that constrains the
build must be testable — if a reviewer cannot check it, rewrite it.

## 5. Decisions

Every non-obvious choice is recorded in this form:

> **Decision:** what was decided
> **Options considered:** what else was on the table
> **Chosen because:** the reasoning
> **Cost accepted:** what this choice costs us
> **Would revisit if:** what evidence would change our mind

## 6. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |

## 7. Acceptance criteria

Checklist. Each line either passes or fails; no partial credit, no adjectives.

- [ ] ...

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 0.1 | `<date>` | `<name>` | Initial draft |

---

## Template rules

1. **Every document uses this header table.** No exceptions.
2. **Status is real.** `Draft` until reviewed by a second person.
3. **Numbered sections.** Cross-references are `03-app-flow.md §4.2`, never "see above".
4. **Testable acceptance criteria.** "Fast" is not a criterion; "p95 < 200 ms measured by
   `scripts/bench.py` over 500 requests" is.
5. **Decisions use the five-line form in §5.** The hackathon report (Part 9.5 of the
   handout) is assembled from these blocks, so writing them now is not overhead.
6. **No forward promises.** If something is not built in the phase under discussion,
   say so and name the phase that covers it.
