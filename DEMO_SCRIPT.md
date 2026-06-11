# Vigil — Demo Script (~2:30)

> Goal: judges *feel* the problem in 15s, see it's real (real data) in 30s,
> watch it work live in 60s, and understand why ClickHouse is the brain in 30s.
> Tagline: **"Someone's always watching over them — so you don't have to worry."**

---

## 0:00–0:20 — THE HOOK (one person talks, no slides yet, just say it)

> "Raise your hand if you have a parent or grandparent living alone.
> Keep it up if you've ever called and felt that little spike of panic when they didn't pick up.
>
> 90% of seniors want to age at home. The thing standing in the way isn't money — it's that
> nobody can be there 24/7. Falls are the number one cause of injury death for older adults.
> And the 'solution' today is a camera that records footage **nobody ever watches.**
>
> We fixed that. This is **Vigil**."

## 0:20–0:50 — GROUND IT IN REAL DATA (Hex dashboard on screen)

> "Vigil is a single $30 camera that *understands* an elderly person's day.
> And before we show it live — this is built on **real data**, not a demo we faked.
>
> [point at dashboard] Every event here came from running our pipeline over real research datasets:
> **real recorded falls** from the UR Fall dataset, **real elderly daily routines** from Toyota Smarthome,
> and **months** of real in-home behavior from the CASAS smart-home project.
>
> That's [N] thousand real events, sitting in ClickHouse, queryable instantly."

*(On screen: Hex dashboard — routine timeline + event counts from the real datasets.)*

## 0:50–1:30 — ASK IT ANYTHING (the agent — natural language → ClickHouse)

> "A worried daughter doesn't write SQL. She just asks."
>
> Type: **"Did mom eat breakfast today?"**
> → *"Yes — kitchen, 8:12 to 8:34am."*
>
> Type: **"How has she been sleeping this week?"**
> → trend chart vs her baseline.
>
> "Plain English in, real answer out — over real behavioral data, in milliseconds."

## 1:30–2:00 — THE LIVE GUT-PUNCH (switch to webcam)

> "But the footage is also live. Here's our camera right now."
>
> [Presenter steps into frame, then **fakes a fall**.]
>
> → Alert fires on the dashboard / phone: **"⚠️ Possible fall detected — 2:14pm, living room. Call her?"**
>
> *(Let the room sit with it for a beat. This is the moment.)*
>
> "Same pipeline. Real time. That alert just went to her family."

## 2:00–2:30 — THE AMBITION + THE FLEX (why it's more than a fall alarm)

> "But a fall is the *obvious* emergency. The real win is what nobody catches.
>
> [point at anomaly view] This is a real CASAS resident. Her bathroom visits crept up 40%
> over two weeks — right before a hospitalization. **No human watching footage sees that drift.**
> ClickHouse does — it compares today against 30 days of baseline behavior in 200 milliseconds.
> That's the difference between an ambulance and a check-up.
>
> Under the hood: computer vision on the edge, raw events in **Postgres**, behavioral
> time-series and vector search in **ClickHouse**, and the family just talks to it in **Hex**.
> Footage never leaves the home — only the alerts do.
>
> **Vigil. Someone's always watching over them — so you don't have to worry.**"

---

## STAGE NOTES
- **Roles:** 1 narrator (talks), 1 driver (types queries / triggers webcam). Rehearse the handoff.
- **The fall is the climax** — everything builds to it. Don't rush 1:30–2:00.
- **Pre-load everything:** datasets already in ClickHouse, queries pre-tested, Hex dashboard open.
- **FALLBACK:** screen-record the full happy path the morning of. If wifi/webcam dies, play the video and narrate over it — never debug live.
- **Say the words** judges check for: *"real data," "ClickHouse," "Postgres," "OLTP and OLAP," "baseline," "Hex," "Gen AI agent."*
- **Time it.** Rehearse 3x. If it runs long, cut from 0:50–1:30 (one query, not two), never from the fall.
