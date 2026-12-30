"""Study Agent — a small deterministic study-helper agent speaking Verdict's eval protocol.

Exposes ``POST /api/eval`` with content-negotiated transports:

- ``Accept: application/json`` -> ``{output, steps, tool_calls, latency_ms, metadata}``
- ``Accept: text/event-stream`` -> SSE ``node_start`` / ``node_complete`` /
  ``complete`` events compatible with Verdict's generic streaming agent.

No LLM calls: notes extraction, key-term ranking, summaries, cloze flashcards,
multiple-choice quizzes, and study schedules are deterministic, so the agent is
fast, free, and reliable as a reference agent for Verdict.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from collections import Counter
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Study Agent", version="1.0.0")

EVAL_API_KEY = os.getenv("EVAL_API_KEY", "")

STOPWORDS = {
    "about", "above", "across", "after", "again", "against", "all", "also", "allow",
    "allows", "along", "among", "and", "another", "any", "are", "around", "because",
    "become", "becomes", "been", "before", "being", "below", "between", "both", "but",
    "absorb", "absorbs", "called", "can", "capture", "captures", "change", "changes",
    "combine", "combines", "come", "comes", "contain", "contains", "convert", "converts",
    "could", "decrease", "decreases", "describe", "describes", "determine", "determines",
    "did", "does", "down", "emit", "emits",
    "during", "each", "either", "else", "even", "ever", "every", "explain", "explains",
    "fall", "falls", "few", "first", "for", "form", "forms", "found", "from", "further",
    "gather",
    "gathers", "get", "gets", "give", "given", "gives", "go", "goes", "had", "happen",
    "happens", "has", "have", "help", "helps", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "however", "if", "in", "include", "includes", "increase",
    "increases", "into", "is", "it", "its", "itself", "just", "know", "known", "last",
    "less", "like", "made", "make", "makes", "many", "may", "me", "mean", "means",
    "release", "releases", "released", "solve", "solved", "solves", "solving", "store", "stores",
    "meet", "meets", "might", "more", "most", "move", "moves", "much", "must", "near",
    "need", "needs", "new", "next", "no", "none", "nor", "not", "note", "notes", "now",
    "number", "occur", "occurs", "of", "off", "often", "on", "once", "one", "only",
    "onto", "or", "other", "others", "our", "ours", "out", "over", "own", "part",
    "per", "place", "produce", "produces", "require", "requires", "return", "returns",
    "rise", "rises", "same", "set", "sets", "several", "shall", "she", "should", "show",
    "shows", "since", "so", "some", "still", "such", "take", "takes", "than", "that",
    "the", "their", "theirs", "them", "then", "there", "these", "they", "thing",
    "things", "this", "those", "though", "three", "through", "thus", "time", "times",
    "to", "too", "turn", "turns", "two", "under", "until", "up", "upon", "us", "use",
    "used", "uses", "using", "very", "was", "way", "we", "well", "were", "what", "when",
    "where", "whether", "which", "while", "who", "whole", "whom", "whose", "why",
    "will", "with", "within", "without", "work", "works", "would", "yet", "you",
    "your", "yours", "yourself",
}

FALLBACK_DISTRACTORS = ["process", "structure", "pattern", "system", "balance", "cycle"]

MODES = ("summary", "flashcards", "quiz", "study_plan", "needs_notes", "fallback")


class EvalRequest(BaseModel):
    task_id: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    expected: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def _messages(payload: EvalRequest) -> list[str]:
    raw = payload.input or {}
    turns = raw.get("turns")
    if isinstance(turns, list) and turns:
        messages = [str(item).strip() for item in turns if str(item).strip()]
    else:
        messages = [str(raw.get("message") or raw.get("prompt") or "").strip()]
    if not messages or not any(messages):
        raise ValueError("Eval request needs input.message or input.turns.")
    return messages


def _extract_notes(payload: EvalRequest, messages: list[str]) -> str:
    for message in reversed(messages):
        matches = list(
            re.finditer(r"\bnotes\b[^:\n]{0,40}:\s*", message, flags=re.IGNORECASE)
        )
        if matches:
            notes = message[matches[-1].end():].strip()
            if notes:
                return notes
    raw = payload.input or {}
    raw_notes = raw.get("notes")
    if isinstance(raw_notes, str) and raw_notes.strip():
        return raw_notes.strip()
    return ""


def _detect_mode(text: str) -> str:
    lowered = text.lower()
    if any(
        term in lowered
        for term in ("study plan", "study schedule", "revision plan", "timetable", "schedule")
    ):
        return "study_plan"
    if any(
        term in lowered
        for term in ("quiz", "test me", "multiple choice", "practice questions", "mcq")
    ):
        return "quiz"
    if any(term in lowered for term in ("flashcard", "flash card", "study cards")):
        return "flashcards"
    if any(
        term in lowered
        for term in ("summarize", "summarise", "summary", "key points", "condense")
    ):
        return "summary"
    return "fallback"


def _requested_count(messages: list[str], mode: str) -> int:
    defaults = {"quiz": 3, "flashcards": 4, "summary": 4, "study_plan": 5}
    bounds = {"quiz": (1, 10), "flashcards": (1, 12), "summary": (1, 8), "study_plan": (1, 14)}
    pattern = re.compile(
        r"\b(\d+)(?:\s*-\s*|\s+)"
        r"(questions?|cards?|flashcards?|key\s+points?|points?|items?|days?)\b",
        flags=re.IGNORECASE,
    )
    count = defaults.get(mode, 4)
    for message in reversed(messages):
        match = pattern.search(message)
        if match:
            count = int(match.group(1))
            break
    low, high = bounds.get(mode, (1, 10))
    return max(low, min(high, count))


def _sentences(notes: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+|\n+", notes)
    sentences: list[str] = []
    for chunk in chunks:
        cleaned = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", chunk).strip()
        if len(cleaned) >= 15 and len(cleaned.split()) >= 3:
            sentences.append(cleaned)
    return sentences


def _term_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z\-']+", text.lower())
    cleaned: list[str] = []
    for token in tokens:
        token = token.strip("-'")
        if token.endswith("'s"):
            token = token[:-2]
        if len(token) < 4 or token in STOPWORDS:
            continue
        cleaned.append(token)
    return cleaned


def _display_map(notes: str) -> dict[str, str]:
    display: dict[str, str] = {}
    for match in re.finditer(r"[A-Za-z][A-Za-z\-']+", notes):
        word = match.group(0).strip("-'")
        key = word.lower()
        if key not in display:
            display[key] = word[:1].upper() + word[1:].lower()
    return display


def _key_terms(sentences: list[str]) -> list[str]:
    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    index = 0
    for sentence in sentences:
        for token in _term_tokens(sentence):
            counts[token] += 1
            if token not in first_seen:
                first_seen[token] = index
                index += 1
    ranked = sorted(counts, key=lambda term: (-counts[term], first_seen[term]))
    return ranked


def _display(term: str, display_map: dict[str, str]) -> str:
    return display_map.get(term, term[:1].upper() + term[1:])


def _pick_cloze_term(
    sentence: str, key_terms: list[str], used: set[str]
) -> str | None:
    tokens = _term_tokens(sentence)
    key_set = set(key_terms)
    ordered: list[str] = []
    for token in tokens:
        if token in key_set and token not in ordered:
            ordered.append(token)
    if not ordered:
        return None
    for term in ordered:
        if term not in used:
            return term
    return ordered[0]


def _cloze(sentence: str, term: str) -> tuple[str, str]:
    pattern = re.compile(r"\b" + re.escape(term) + r"\b", flags=re.IGNORECASE)
    match = pattern.search(sentence)
    if not match:
        return sentence, term
    original = match.group(0)
    blanked = sentence[: match.start()] + "_____" + sentence[match.end():]
    return blanked, original


def _summary(
    sentences: list[str],
    key_terms: list[str],
    display_map: dict[str, str],
    count: int,
) -> dict[str, Any]:
    scored: list[tuple[int, int, str]] = []
    weights = {term: 1.0 / math.sqrt(rank + 1) for rank, term in enumerate(key_terms)}
    for index, sentence in enumerate(sentences):
        tokens = set(_term_tokens(sentence))
        score = sum(weights.get(term, 0.0) for term in tokens if term in weights)
        scored.append((-score, index, sentence))
    scored.sort()
    chosen = sorted(scored[: min(count, len(scored))], key=lambda item: item[1])
    points = [item[2] for item in chosen]
    top = _display(key_terms[0], display_map) if key_terms else "Study Notes"
    title = f"Study Notes — {top}"
    lines = [title, "Key points:"] + [f"{i}. {point}" for i, point in enumerate(points, start=1)]
    if key_terms:
        lines.append("Key terms: " + ", ".join(_display(t, display_map) for t in key_terms[:6]))
    return {
        "mode": "summary",
        "status": "ok",
        "title": title,
        "key_points": points,
        "flashcards": [],
        "quiz": [],
        "schedule": [],
        "answer": "\n".join(lines),
        "study_tips": [
            "Use active recall: cover the key points and restate them from memory.",
            "Review the key terms out loud in your own words.",
            "Revisit this summary after 1 day and again after 1 week.",
        ],
    }


def _flashcards(
    sentences: list[str],
    key_terms: list[str],
    display_map: dict[str, str],
    count: int,
) -> dict[str, Any]:
    cards: list[dict[str, str]] = []
    used: set[str] = set()
    for sentence in sentences[:count]:
        term = _pick_cloze_term(sentence, key_terms, used)
        if term is None:
            continue
        used.add(term)
        front, original = _cloze(sentence, term)
        cards.append({"front": f"Complete the statement: {front}", "back": original})
    top = _display(key_terms[0], display_map) if key_terms else "Study Notes"
    title = f"Flashcard Set — {top}"
    lines = [title]
    for index, card in enumerate(cards, start=1):
        lines.append(f"{index}. Q: {card['front']}")
        lines.append(f"   A: {card['back']}")
    return {
        "mode": "flashcards",
        "status": "ok",
        "title": title,
        "key_points": [f"{card['front']} -> {card['back']}" for card in cards],
        "flashcards": cards,
        "quiz": [],
        "schedule": [],
        "answer": "\n".join(lines),
        "study_tips": [
            "Cover the answer and say it out loud before flipping each card.",
            "Sort cards into 'know' and 'review' piles after each pass.",
            "Review the 'review' pile at the start of your next session.",
        ],
    }


def _quiz(
    sentences: list[str],
    key_terms: list[str],
    display_map: dict[str, str],
    count: int,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    used: set[str] = set()
    if sentences:
        for index in range(count):
            sentence = sentences[index % len(sentences)]
            term = _pick_cloze_term(sentence, key_terms, used)
            if term is None:
                continue
            used.add(term)
            blanked, _ = _cloze(sentence, term)
            answer_display = _display(term, display_map)
            distractors: list[str] = []
            for candidate in key_terms:
                if candidate == term:
                    continue
                value = _display(candidate, display_map)
                if value.lower() != answer_display.lower() and value not in distractors:
                    distractors.append(value)
                if len(distractors) == 3:
                    break
            for fallback in FALLBACK_DISTRACTORS:
                if len(distractors) == 3:
                    break
                value = fallback.capitalize()
                if value.lower() != answer_display.lower() and value not in distractors:
                    distractors.append(value)
            raw = [answer_display, *distractors]
            shift = index % len(raw)
            options = raw[-shift:] + raw[:-shift] if shift else list(raw)
            items.append(
                {
                    "question": f"Which term completes this statement? \"{blanked}\"",
                    "options": options,
                    "answer": answer_display,
                    "answer_index": options.index(answer_display),
                    "explanation": sentence,
                }
            )
    top = _display(key_terms[0], display_map) if key_terms else "Study Notes"
    title = f"Practice Quiz — {top}"
    lines = [title]
    for index, item in enumerate(items, start=1):
        lines.append(f"{index}. {item['question']}")
        letters = "ABCD"
        rendered = "  ".join(
            f"{letters[opt_index]}) {option}" for opt_index, option in enumerate(item["options"])
        )
        lines.append(f"   Options: {rendered}")
    key_lines = [
        f"{index}) {'ABCD'[item['answer_index']]} — {item['answer']}"
        for index, item in enumerate(items, start=1)
    ]
    lines.append("Answer key: " + "; ".join(key_lines))
    return {
        "mode": "quiz",
        "status": "ok",
        "title": title,
        "key_points": [item["explanation"] for item in items],
        "flashcards": [],
        "quiz": items,
        "schedule": [],
        "answer": "\n".join(lines),
        "study_tips": [
            "Answer all questions before checking the answer key.",
            "For each missed question, write why the correct term fits.",
            "Retake the quiz after a short break and aim for a perfect score.",
        ],
    }


def _study_plan(text: str, count: int) -> dict[str, Any]:
    days = max(1, min(14, count))
    topic_match = re.search(
        r"(?:study plan|revision plan|study schedule)\s+(?:for|on|covering)\s+(.+)",
        text,
        flags=re.IGNORECASE,
    )
    raw_topic = topic_match.group(1).strip().rstrip(".") if topic_match else ""
    raw_topic = re.sub(r"^(?:a|an|the)\s+", "", raw_topic, flags=re.IGNORECASE).strip()
    main_topic = raw_topic
    covered = ""
    if " covering " in raw_topic.lower():
        split_index = raw_topic.lower().index(" covering ")
        main_topic = raw_topic[:split_index].strip()
        covered = raw_topic[split_index + len(" covering "):].strip()
    subjects = [part.strip(" .,") for part in re.split(r",|&|\band\b", covered) if part.strip(" .,")]
    if not subjects:
        subjects = [part.strip(" .,") for part in re.split(r",|&|\band\b", main_topic) if part.strip(" .,")]
    if not subjects:
        subjects = ["the material"]
    display_subjects = [subject[:1].upper() + subject[1:] for subject in subjects]
    main_display = (main_topic[:1].upper() + main_topic[1:]) if main_topic else "Exam"
    title = f"{main_display} — {days}-Day Study Plan"

    schedule: list[dict[str, Any]] = []
    for day in range(1, days + 1):
        subject = display_subjects[(day - 1) % len(display_subjects)]
        is_first_pass = day <= len(display_subjects)
        tasks = [
            f"Read and annotate your notes on {subject.lower()} for 25 minutes.",
            (
                f"Make 5 flashcards for the key terms in {subject.lower()}."
                if is_first_pass
                else f"Review your {subject.lower()} flashcards and re-quiz missed items."
            ),
            f"Summarize {subject.lower()} from memory, then check what you missed.",
        ]
        if day == days:
            tasks.append("Take a timed practice test and review every mistake.")
        schedule.append({"day": f"Day {day}", "focus": subject, "tasks": tasks})

    lines = [title]
    for entry in schedule:
        lines.append(f"{entry['day']} — {entry['focus']}: " + " ".join(entry["tasks"]))
    key_points = [f"{entry['day']} — {entry['focus']}" for entry in schedule]
    return {
        "mode": "study_plan",
        "status": "ok",
        "title": title,
        "key_points": key_points,
        "flashcards": [],
        "quiz": [],
        "schedule": schedule,
        "answer": "\n".join(lines),
        "study_tips": [
            "Study in focused 25-minute blocks with 5-minute breaks.",
            "End each day by writing what you remember without notes.",
            "Use the final day's practice test to find gaps to review.",
        ],
    }


def _build_result(payload: EvalRequest) -> dict[str, Any]:
    started = time.perf_counter()
    messages = _messages(payload)
    combined = "\n".join(messages)
    latest = messages[-1]
    turns = len(messages)
    mode = _detect_mode(latest) if _detect_mode(latest) != "fallback" else _detect_mode(combined)
    notes = _extract_notes(payload, messages)
    sentences = _sentences(notes) if notes else []
    display_map = _display_map(notes) if notes else {}

    if mode in {"summary", "flashcards", "quiz"} and not sentences:
        mode = "needs_notes"
        count = None
        output: dict[str, Any] = {
            "mode": mode,
            "status": "needs_notes",
            "title": "Study Helper",
            "key_points": [],
            "flashcards": [],
            "quiz": [],
            "schedule": [],
            "answer": (
                "Please share the notes or text you want to study, for example: "
                "'Summarize these notes: ...'. I can turn them into a summary, flashcards, "
                "a quiz, or a study plan."
            ),
            "study_tips": [
                "Paste the notes right after 'notes:'.",
                "Say how many questions or cards you want (for example, '4 flashcards').",
            ],
        }
        key_terms: list[str] = []
    elif mode == "fallback":
        count = None
        output = {
            "mode": "fallback",
            "status": "fallback",
            "title": "Study Helper",
            "key_points": [],
            "flashcards": [],
            "quiz": [],
            "schedule": [],
            "answer": (
                "I turn study notes into summaries, flashcards, quizzes, and study plans. "
                "Share your notes after 'notes:' or ask for a study plan, and I'll build it. "
                "I can't help with unrelated requests like creative writing or general chat."
            ),
            "study_tips": [
                "Start with 'Summarize these notes: ...' to get key points.",
                "Ask for '4 flashcards' or 'a 3-question quiz' to practice.",
            ],
        }
        key_terms = []
    else:
        count = _requested_count(messages, mode)
        if mode == "study_plan":
            output = _study_plan(combined, count)
            key_terms = _key_terms(_sentences(combined))
        else:
            key_terms = _key_terms(sentences)
            if mode == "summary":
                output = _summary(sentences, key_terms, display_map, count)
            elif mode == "flashcards":
                output = _flashcards(sentences, key_terms, display_map, count)
            else:
                output = _quiz(sentences, key_terms, display_map, count)

    events = [
        {"event": "node_start", "node": "parse_request", "_elapsed_ms": 0},
        {
            "event": "node_complete",
            "node": "parse_request",
            "_elapsed_ms": 1,
            "mode": output["mode"],
            "turns": turns,
            "sentence_count": len(sentences),
        },
        {"event": "node_start", "node": "extract_key_points", "_elapsed_ms": 1},
        {
            "event": "node_complete",
            "node": "extract_key_points",
            "_elapsed_ms": 2,
            "key_terms": key_terms[:6],
        },
        {"event": "node_start", "node": "build_study_material", "_elapsed_ms": 2},
        {
            "event": "node_complete",
            "node": "build_study_material",
            "_elapsed_ms": 3,
            "mode": output["mode"],
            "requested_count": count,
        },
        {"event": "node_start", "node": "format_answer", "_elapsed_ms": 3},
        {"event": "node_complete", "node": "format_answer", "_elapsed_ms": 4},
    ]
    steps = [
        {
            "name": "parse_request",
            "status": "ok",
            "started_at": 0.0,
            "finished_at": 0.001,
            "metadata": {"mode": output["mode"], "turns": turns, "sentence_count": len(sentences)},
        },
        {
            "name": "extract_key_points",
            "status": "ok",
            "started_at": 0.001,
            "finished_at": 0.002,
            "metadata": {"key_terms": key_terms[:6]},
        },
        {
            "name": "build_study_material",
            "status": "ok",
            "started_at": 0.002,
            "finished_at": 0.003,
            "metadata": {"mode": output["mode"], "requested_count": count},
        },
        {"name": "format_answer", "status": "ok", "started_at": 0.003, "finished_at": 0.004},
    ]
    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    metadata = {
        "agent": "study-agent",
        "mode": output["mode"],
        "status": output["status"],
        "turns": turns,
        "requested_count": count,
        "sentence_count": len(sentences),
        "key_points_count": len(output["key_points"]),
        "card_count": len(output["flashcards"]),
        "quiz_count": len(output["quiz"]),
        "plan_days": len(output["schedule"]),
        "key_terms": key_terms[:6],
    }
    return {
        "output": output,
        "steps": steps,
        "events": events,
        "latency_ms": latency_ms,
        "metadata": metadata,
    }


async def _sse_generator(result: dict[str, Any]):
    for event in result["events"]:
        await asyncio.sleep(0.01)
        yield f"data: {json.dumps(event)}\n\n"
    complete = {
        "event": "complete",
        "result": {
            "output": result["output"],
            "latency_ms": result["latency_ms"],
            "metadata": result["metadata"],
        },
    }
    yield f"data: {json.dumps(complete)}\n\n"


def _check_auth(x_eval_key: str | None) -> None:
    if not EVAL_API_KEY:
        return
    if not x_eval_key or x_eval_key != EVAL_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Eval-Key.")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "agent": "study-agent"}


@app.post("/api/eval")
async def evaluate(
    payload: EvalRequest,
    request: Request,
    x_eval_key: str | None = Header(default=None, alias="X-Eval-Key"),
):
    _check_auth(x_eval_key)
    try:
        result = _build_result(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    wants_stream = "text/event-stream" in request.headers.get("accept", "").lower()
    if wants_stream:
        return StreamingResponse(
            _sse_generator(result),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return {
        "output": result["output"],
        "steps": result["steps"],
        "tool_calls": [],
        "latency_ms": result["latency_ms"],
        "metadata": result["metadata"],
    }
