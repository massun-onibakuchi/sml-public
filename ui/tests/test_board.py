"""The LAPIS board composes the play host with ONNX search: an agent seat moves by its own
search and reports it for display, two agents play each other, and a restart resolves a
logged actor by its payload."""

from __future__ import annotations

import json
import time
import urllib.request


def _get(url: str) -> dict:
    with urllib.request.urlopen(url) as response:
        return json.load(response)


def _post(url: str, body: dict) -> int:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:
        return response.status


TURN = {"kind": "turn", "human_seconds": 600, "agent_seconds": 1, "timeout": "flag"}


def _match(url: str, seats: list[dict]) -> int:
    assert _post(url + "api/match", {
        "seats": seats, "show_analysis": True, "time_control": TURN, "seed": "7",
    }) == 200
    match = _get(url + "api/state")["match_id"]
    assert _post(url + "api/start", {"match_id": match}) == 200
    return match


def test_an_agent_moves_reports_and_restarts_as_the_logged_actor(board_url, onnx_actor) -> None:
    actor = _get(board_url + "api/config")["actors"][0]
    assert actor["actor"]["payload_sha256"] == onnx_actor.manifest["payload_sha256"]
    agent = {"kind": "agent", "actor": actor["label"], "ponder": False}
    match = _match(board_url, [{"kind": "human"}, agent])
    deadline = time.monotonic() + 60
    played = 0
    while True:
        assert time.monotonic() < deadline
        state = _get(board_url + f"api/state?match={match}")
        if state["choices"]:
            if played == 2:
                break
            key = state["choices"][0]["key"]
            assert _post(board_url + "api/play", {
                "match_id": match, "key": key, "revision": state["revision"],
            }) == 200
            played += 1
        time.sleep(0.05)
    search = state["last_search"]
    assert search["seat"] == 1 and search["root_visits"] > 0
    assert search.get("concealed") or search["top_candidates"][0]["text"]
    log = _get(board_url + "api/export.json")
    assert actor["actor"]["payload_sha256"] in log["game_id"]

    assert _post(board_url + "api/pause", {"match_id": match}) == 200
    assert _post(board_url + "api/restore", {"game_id": log["game_id"]}) == 200
    restored = _get(board_url + "api/state")
    assert restored["status"] == "paused"
    assert restored["seats"][1]["actor"] == actor
    assert restored["log"] == _get(board_url + "api/export.json")["steps"]
    records = _get(board_url + "api/archive")["records"]
    assert [record["actor"] for record in records] == [actor]


def test_two_agents_play_each_other_from_their_own_seats(board_url) -> None:
    label = _get(board_url + "api/config")["actors"][0]["label"]
    agent = {"kind": "agent", "actor": label, "ponder": False}
    match = _match(board_url, [agent, agent])
    deadline = time.monotonic() + 60
    while len([step for step in _get(board_url + f"api/state?match={match}")["log"] if not step["forced"]]) < 4:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert _post(board_url + "api/pause", {"match_id": match}) == 200
    archived = _get(board_url + "api/export.json")
    seats = {step["search"]["seat"] for step in archived["steps"] if step["search"]}
    assert seats == {0, 1}
