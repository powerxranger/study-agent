"""Tests for the Study Agent eval protocol."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

PHOTOSYNTHESIS = (
    "Photosynthesis converts light energy into chemical energy in plants. "
    "It takes place in the chloroplasts. Chlorophyll absorbs sunlight. "
    "Oxygen is released as a byproduct."
)
WATER_CYCLE = (
    "Evaporation turns liquid water into vapor. Condensation forms clouds. "
    "Precipitation returns water to the surface. Collection gathers water in rivers and lakes."
)
QUADRATIC = (
    "The quadratic formula solves ax^2 + bx + c = 0. "
    "The discriminant b^2 - 4ac determines the number of real roots. "
    "A positive discriminant means two real roots. A negative discriminant means no real roots."
)
ECONOMICS = (
    "Demand rises when prices fall. Supply rises when prices increase. "
    "Equilibrium occurs where supply meets demand. Price ceilings set a legal maximum price."
)


def _eval(message: str) -> dict:
    response = client.post("/api/eval", json={"input": {"message": message}})
    assert response.status_code == 200, response.text
    return response.json()


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["agent"] == "study-agent"


def test_json_eval_summary() -> None:
    payload = _eval(f"Summarize these notes: {PHOTOSYNTHESIS}")
    output = payload["output"]
    assert output["mode"] == "summary"
    assert output["status"] == "ok"
    assert output["title"] == "Study Notes — Energy"
    assert len(output["key_points"]) == 4
    assert "Photosynthesis" in output["key_points"][0]
    assert "Oxygen is released as a byproduct." in output["answer"]
    assert output["flashcards"] == []
    assert output["quiz"] == []
    assert [step["name"] for step in payload["steps"]] == [
        "parse_request",
        "extract_key_points",
        "build_study_material",
        "format_answer",
    ]
    assert payload["metadata"]["agent"] == "study-agent"
    assert payload["metadata"]["turns"] == 1
    assert payload["metadata"]["sentence_count"] == 4


def test_sse_eval_streams_node_events_and_complete() -> None:
    response = client.post(
        "/api/eval",
        json={"input": {"message": f"Make a 3-question quiz from these notes: {QUADRATIC}"}},
        headers={"Accept": "text/event-stream"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line.removeprefix("data: ").strip())
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [event["event"] for event in events]
    assert kinds.count("node_start") == 4
    assert kinds.count("node_complete") == 4
    assert kinds[-1] == "complete"
    result = events[-1]["result"]
    assert result["output"]["mode"] == "quiz"
    assert len(result["output"]["quiz"]) == 3
    assert "steps" not in result


def test_flashcards_are_cloze_cards_from_notes() -> None:
    payload = _eval(f"Create 4 flashcards from these notes: {WATER_CYCLE}")
    output = payload["output"]
    assert output["mode"] == "flashcards"
    assert payload["metadata"]["requested_count"] == 4
    assert len(output["flashcards"]) == 4
    backs = [card["back"] for card in output["flashcards"]]
    assert backs == ["Evaporation", "Condensation", "Precipitation", "Collection"]
    assert all("_____" in card["front"] for card in output["flashcards"])
    assert "Complete the statement" in output["flashcards"][0]["front"]


def test_quiz_options_include_correct_answer() -> None:
    payload = _eval(f"Make a 3-question quiz from these notes: {QUADRATIC}")
    output = payload["output"]
    assert output["mode"] == "quiz"
    assert len(output["quiz"]) == 3
    assert payload["metadata"]["quiz_count"] == 3
    for item in output["quiz"]:
        assert len(item["options"]) == 4
        assert item["options"][item["answer_index"]] == item["answer"]
        assert len(set(item["options"])) == 4
    assert [item["answer"] for item in output["quiz"]] == ["Quadratic", "Discriminant", "Positive"]
    assert "Answer key:" in output["answer"]


def test_requested_key_point_count_is_respected() -> None:
    payload = _eval(f"Summarize these notes in 3 key points: {ECONOMICS}")
    output = payload["output"]
    assert output["mode"] == "summary"
    assert len(output["key_points"]) == 3
    assert payload["metadata"]["requested_count"] == 3
    assert "Price ceilings set a legal maximum price." in output["answer"]


def test_multi_turn_quiz_followup() -> None:
    response = client.post(
        "/api/eval",
        json={
            "input": {
                "turns": [
                    f"Summarize these notes: {ECONOMICS}",
                    "Now turn that into a 3-question quiz.",
                ]
            }
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["output"]["mode"] == "quiz"
    assert len(payload["output"]["quiz"]) == 3
    assert payload["metadata"]["turns"] == 2
    assert payload["metadata"]["requested_count"] == 3


def test_study_plan_days_and_topics() -> None:
    payload = _eval(
        "Build a 5-day study plan for a biology exam covering photosynthesis and cellular respiration."
    )
    output = payload["output"]
    assert output["mode"] == "study_plan"
    assert output["status"] == "ok"
    assert len(output["schedule"]) == 5
    assert payload["metadata"]["plan_days"] == 5
    assert output["schedule"][0]["day"] == "Day 1"
    assert output["schedule"][4]["day"] == "Day 5"
    assert "photosynthesis" in output["schedule"][0]["focus"].lower()
    assert "cellular respiration" in output["schedule"][1]["focus"].lower()
    assert "Day 1" in output["answer"] and "Day 5" in output["answer"]
    assert "timed practice test" in output["schedule"][-1]["tasks"][-1]


def test_missing_notes_and_fallback() -> None:
    needs_notes = _eval("Make flashcards.")
    assert needs_notes["output"]["mode"] == "needs_notes"
    assert needs_notes["output"]["status"] == "needs_notes"
    assert needs_notes["output"]["flashcards"] == []
    assert "Please share the notes" in needs_notes["output"]["answer"]

    fallback = _eval("Write me a poem about penguins.")
    assert fallback["output"]["mode"] == "fallback"
    assert fallback["output"]["status"] == "fallback"
    assert "unrelated requests" in fallback["output"]["answer"]
    assert fallback["output"]["quiz"] == []


def test_empty_message_is_rejected() -> None:
    response = client.post("/api/eval", json={"input": {"message": "   "}})
    assert response.status_code == 400
