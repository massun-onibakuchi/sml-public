from __future__ import annotations

import json
import re

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

from splendor_game import Catalog, Episode  # noqa: E402
from splendor_ai.bindings import STANDARD_CATALOG  # noqa: E402

_TIMEOUT_MS = 20_000
_YOUR_TURN = re.compile(r"^Your turn")


@pytest.fixture
def page(board_url):
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except sync_api.Error as error:
            if "Executable doesn't exist" not in str(error):
                raise
            pytest.skip("Chromium is not installed: run `playwright install chromium`")
        context = browser.new_context(
            viewport={"width": 1600, "height": 1000},
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(board_url)
        yield page
        assert errors == []
        browser.close()


def _take_three(page) -> None:
    for color in ("blue", "green", "red"):
        expect(page.get_by_test_id(f"bank-{color}")).to_have_class(
            re.compile("pickable")
        )
        page.get_by_test_id(f"bank-{color}").click()


def _state(page) -> dict:
    return page.evaluate("fetch('/api/state').then((response) => response.json())")


def test_a_human_plays_reviews_and_exports_a_game(page) -> None:
    by = page.get_by_test_id

    expect(by("view-start")).to_be_visible()
    expect(by("settings")).to_be_hidden()
    by("btn-custom").click()
    expect(by("settings")).to_be_visible()
    expect(by("set-seat-0")).to_have_value("human")
    expect(by("set-seat-1")).to_have_value("agent:Test actor @1")
    by("set-human-seconds").fill("600")
    by("set-agent-seconds").fill("1")
    by("set-advanced").click()
    expect(by("set-ponder")).to_be_checked()
    by("set-analysis").check()
    by("set-seed").fill("12345")
    by("set-create").click()
    expect(by("status")).to_have_text("Ready")
    expect(by("seed")).to_have_text("12345")

    expect(page.locator('[data-testid^="market-"][data-card]')).to_have_count(12)
    expect(page.locator('[data-testid^="noble-"]')).to_have_count(3)
    expect(by("bank-gold")).to_have_text("5")
    for tier in (1, 2, 3):
        expect(by(f"deck-{tier}")).to_be_disabled()
    for seat in (0, 1):
        expect(by(f"p{seat}-prestige")).to_contain_text("0")
        expect(by(f"p{seat}-token-total")).to_have_text("0 / 10")

    by("btn-start").click()
    expect(by("status")).to_have_text("Running")
    expect(by("turn")).to_have_text(_YOUR_TURN, timeout=_TIMEOUT_MS)
    expect(by("ai-status")).to_contain_text("thinking during your turn")
    expect(by("live-analysis")).to_contain_text(
        "expects you to play", timeout=_TIMEOUT_MS
    )

    by("bank-gold").click()
    expect(by("toast")).to_contain_text("Gold")
    _take_three(page)
    expect(by("btn-confirm")).to_be_enabled()
    by("btn-undo").click()
    expect(by("btn-confirm")).to_be_disabled()
    by("btn-cancel").click()
    expect(by("draft")).to_have_text("")
    _take_three(page)
    by("btn-confirm").click()

    expect(page.locator('[data-testid^="log-"]')).to_have_count(2, timeout=_TIMEOUT_MS)
    expect(by("turn")).to_have_text(_YOUR_TURN, timeout=_TIMEOUT_MS)
    # The human's move shows its change: pondered value before, own search after.
    expect(by("win-estimate")).to_have_text(re.compile(r"^\d+%$"))
    expect(page.locator('[data-testid^="reaction-"]').first).to_have_text(
        re.compile(r"^ [+−±]\d+\.\d%$")
    )
    expect(by("p0-token-total")).to_have_text("3 / 10")

    by("market-8").click()
    expect(by("card-menu")).to_be_visible()
    expect(by("menu-buy-0")).to_be_disabled()
    page.keyboard.press("Escape")
    expect(by("card-menu")).to_be_hidden()
    by("market-8").click()
    by("menu-reserve").click()
    expect(by("p0-reserves").locator("[data-card]")).to_have_count(
        1, timeout=_TIMEOUT_MS
    )
    expect(by("p0-token-gold")).to_have_text("1")
    expect(by("turn")).to_have_text(_YOUR_TURN, timeout=_TIMEOUT_MS)
    shown = page.locator('[data-testid^="log-"]').evaluate_all(
        "(items) => items.map((item) => Number(item.dataset.testid.slice(4)))"
    )
    assert shown == sorted(shown, reverse=True)

    # A blind reservation shows the card to its owner only; the log names its tier.
    for tier in (1, 2, 3):
        expect(by(f"deck-{tier}")).to_be_enabled()
    by("deck-2").click()
    expect(by("card-menu")).to_be_visible()
    by("menu-reserve").click()
    peek = by("p0-reserves").get_by_role("button", name=re.compile("Peek privately"))
    expect(peek).to_be_visible(timeout=_TIMEOUT_MS)
    expect(by("p0-reserves").locator("[data-card]")).to_have_count(1)
    expect(by("p0-token-gold")).to_have_text("2")
    expect(
        page.locator('[data-testid^="log-"]').filter(has_text="tier-2 card from the deck")
    ).to_have_count(1, timeout=_TIMEOUT_MS)
    expect(by("turn")).to_have_text(_YOUR_TURN, timeout=_TIMEOUT_MS)
    drawn = next(card for card in _state(page)["board"]["players"][0]["reserves"] if card["concealed"])
    peek.click()
    private_face = by("p0-reserves").get_by_role("button", name=re.compile("Hide card"))
    expect(private_face).to_have_attribute("data-card", str(drawn["card_id"]))
    private_face.click()
    expect(peek).to_be_visible()
    expect(by("card-menu")).to_be_hidden()

    by("btn-pause").click()
    expect(by("status")).to_have_text("Paused")
    # Moves are numbered by resulting position; the setup is 0.
    last = len(_state(page)["history"]) - 1
    expect(page.locator(".log li .position").first).to_have_text(f"{last}.")
    by("position-start").click()
    expect(by("review-label")).to_have_text(f"Reviewing position 0 / {last}")
    expect(by("position-start")).to_have_class(re.compile("current"))
    by("btn-live").click()
    by("btn-first").click()
    expect(by("review-label")).to_have_text(re.compile(r"Reviewing position 0 / \d+"))
    expect(by("p0-token-total")).to_have_text("0 / 10")
    by("bank-white").click()
    expect(by("toast")).to_contain_text("Return to the live position")
    by("btn-forward").click()
    expect(by("review-label")).to_have_text(re.compile(r"Reviewing position 1 / \d+"))
    by("btn-live").click()
    # Three gems plus two reservations' gold.
    expect(by("p0-token-total")).to_have_text("5 / 10")
    by("btn-pause").click()
    expect(by("status")).to_have_text("Running")

    with page.expect_download() as download:
        by("dl-json").click()
    with open(download.value.path(), encoding="utf-8") as stream:
        export = json.load(stream)
    human_moves = [step for step in export["steps"] if step["actor"] == 0 and not step["forced"]]
    assert all(step["ponder"]["kind"] == "ponder" for step in human_moves)
    assert export["seed"] == "12345"
    assert export["time_control"] == {
        "kind": "turn", "human_seconds": 600, "agent_seconds": 1, "timeout": "flag"
    }
    replay = Episode(
        Catalog(STANDARD_CATALOG), 2, export["max_game_plies"], int(export["setup_seed"]),
        int(export["episode_seed"]),
    )
    for step in export["steps"]:
        if not step["forced"]:
            replay.select(step["action_key"])
    assert json.loads(replay.observe(0)) == _state(page)["board"]

    log_count = page.locator('[data-testid^="log-"]').count()
    by("btn-settings").click()
    by("restore-advanced").click()
    by("restore-file").set_input_files(download.value.path())
    by("restore-upload").click()
    expect(by("status")).to_have_text("Paused", timeout=_TIMEOUT_MS)
    assert _state(page)["board"] == json.loads(replay.observe(0))
    expect(page.locator('[data-testid^="log-"]')).to_have_count(log_count)

    by("btn-settings").click()
    by(f"restore-{export['game_id']}").click()
    expect(by("status")).to_have_text("Paused", timeout=_TIMEOUT_MS)
    by("btn-pause").click()
    expect(by("status")).to_have_text("Running")
    expect(by("turn")).to_have_text(_YOUR_TURN, timeout=_TIMEOUT_MS)


def test_quick_game_starts_an_assisted_match_at_once(page) -> None:
    by = page.get_by_test_id
    expect(by("view-start")).to_be_visible()
    by("btn-quick").click()

    sync_api.expect(page).to_have_url(re.compile("#/play$"), timeout=_TIMEOUT_MS)
    expect(by("status")).to_have_text("Running", timeout=_TIMEOUT_MS)
    expect(by("settings")).to_be_hidden()
    settings = _state(page)["settings"]
    assert settings["show_analysis"] is True
    assert sorted(seat["name"] for seat in _state(page)["seats"]) == ["Human", "Test actor @1"]
    assert settings["time_control"] == {
        "kind": "turn", "human_seconds": 120, "agent_seconds": 3, "timeout": "flag"
    }
    expect(by("seed")).to_have_text(settings["seed"])


def test_two_humans_share_the_board_from_their_own_seats(page) -> None:
    by = page.get_by_test_id
    by("btn-custom").click()
    by("set-seat-0").select_option("human")
    by("set-seat-1").select_option("human")
    by("set-create").click()
    by("btn-start").click()
    expect(by("turn")).to_have_text(re.compile(r"^Human 1's turn"), timeout=_TIMEOUT_MS)
    _take_three(page)
    by("btn-confirm").click()
    expect(by("turn")).to_have_text(re.compile(r"^Human 2's turn"), timeout=_TIMEOUT_MS)
    assert _state(page)["perspective"] == 0  # default seat stays the first human's
    expect(by("p1-token-total")).to_have_text("0 / 10")
    _take_three(page)
    by("btn-confirm").click()
    expect(by("turn")).to_have_text(re.compile(r"^Human 1's turn"), timeout=_TIMEOUT_MS)
    expect(by("p1-token-total")).to_have_text("3 / 10")

    by("btn-copy-json").click()
    expect(by("toast")).to_have_text("Copied the JSON log.")
    copied = json.loads(page.evaluate("navigator.clipboard.readText()"))

    page.evaluate("""() => {
        navigator.clipboard.write = async () => { throw new DOMException("denied", "NotAllowedError"); };
    }""")
    by("btn-copy-json").click()
    expect(by("toast")).to_contain_text("Use the .json download instead")

    with page.expect_download() as download:
        by("dl-json").click()
    with open(download.value.path(), encoding="utf-8") as stream:
        exported = json.load(stream)
    assert copied["game_id"] == exported["game_id"]
    assert copied["steps"] == exported["steps"]
