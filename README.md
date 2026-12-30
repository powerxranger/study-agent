# Study Agent

A tiny deterministic study-helper agent that speaks **Verdict's generic eval protocol** — a reference agent proving that the eval harness is agent-agnostic.

**Live Verdict workspace:** https://verdict-workbench.vercel.app/agents/study-agent

- No LLM calls: notes extraction, key-term ranking, summaries, cloze flashcards, multiple-choice quizzes, and study schedules are deterministic (fast, free, reliable).
- `POST /api/eval` supports **both** transports via content negotiation:
  - `Accept: application/json` → `{output, steps, tool_calls, latency_ms, metadata}`
  - `Accept: text/event-stream` → `node_start` / `node_complete` / `complete` SSE events
- Modes: `summary`, `flashcards`, `quiz`, `study_plan`, plus `needs_notes` and `fallback` guards. Multi-turn requests are supported (for example: notes first, then "turn that into a 3-question quiz").
- Emits trace steps (`parse_request`, `extract_key_points`, `build_study_material`, `format_answer`), structured output (`mode`, `status`, `title`, `key_points`, `flashcards`, `quiz`, `schedule`, `answer`, `study_tips`), and metadata (`mode`, `status`, `turns`, `requested_count`, `card_count`, `quiz_count`, `plan_days`, `key_terms`).
- Optional static auth: set `EVAL_API_KEY` and send `X-Eval-Key`; open when unset.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8003
```

```bash
curl -s http://127.0.0.1:8003/api/eval \
  -H "Content-Type: application/json" \
  -d '{"input":{"message":"Create 4 flashcards from these notes: Evaporation turns liquid water into vapor. Condensation forms clouds. Precipitation returns water to the surface. Collection gathers water in rivers and lakes."}}'
```

## Evaluate with Verdict

- **Public workspace:** https://verdict-workbench.vercel.app/agents/study-agent — overview, tasks, runs, compare, batch, and judge scores are public.
- **Manage it:** on the workspace, click **Owner Token** and paste this agent's owner token (kept privately by the owner, never committed) to unlock Edit/Delete, suite import, batches, and judge scoring.
- **Connect a new instance:** open https://verdict-workbench.vercel.app/#connect → **Publish Agent**
  - URL: `https://study-agent-c1kp.onrender.com/api/eval` (or your own deployment / local `/api/eval`)
  - Response mode: **SSE stream** (or JSON)
  - Auth header: `X-Eval-Key`, scheme blank, API key: your `EVAL_API_KEY` if set
  - Publishing returns a one-time owner token for the new agent.
- **Suite file:** [`suite/study-suite.json`](suite/study-suite.json) — 8 tasks, smoke tier of 4, declarative checks + `study_quality` judge rubric. Import it from the workspace **Tasks** tab.
- Run a task live in **Run & Inspect**, or run the smoke/full tier as a batch.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
