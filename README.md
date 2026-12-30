# Study Agent

A tiny deterministic study-helper agent that speaks **Verdict's generic eval protocol** — a reference agent proving that the eval harness is agent-agnostic.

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

1. In Verdict Workbench → **Publish Agent** (or admin connect):
   - URL: `https://study-agent-xxxx.onrender.com/api/eval` (or local `/api/eval`)
   - Response mode: **SSE stream** (or JSON)
   - Auth header: `X-Eval-Key`, scheme blank, API key: your `EVAL_API_KEY` if set
2. **Tasks** → import [`suite/study-suite.json`](suite/study-suite.json) (8 tasks, smoke tier of 4, declarative checks + rubric judge).
3. Run a task live, inspect trace/metrics/judge, or run the smoke tier as a batch.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
