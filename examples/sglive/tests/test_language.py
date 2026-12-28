"""The page in both languages, in a real browser without a gateway."""

import re
from pathlib import Path

import pytest
from playwright.sync_api import Page, sync_playwright

CLIENT_HTML = Path(__file__).resolve().parent.parent / "client" / "index.html"
CHINESE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
CLICK = {"action": "click", "element": "Open", "again": True, "checkout": True}
QUESTION = {"type": "assistant_message", "kind": "question", "text": "Which one?"}
EVENTS = [
    {"type": "front_ready"},
    {"type": "speech_started"},
    {"type": "speech_stopped"},
    {"type": "user_text", "text": "Open mail", "partial": True},
    {"type": "phase", "phase": "routing"},
    {"type": "task", "text": "Open mail", "route": "look"},
    {"type": "speech_started"},
    {"type": "action_started", "action_id": 1, "action": CLICK},
    {"type": "confirm_request", "id": 1, "action": CLICK, "desktop": True},
    {"type": "action", "action_id": 1, "action": CLICK, "status": "failed"},
    {"type": "action_feedback", "action_id": 1, "status": "no_effect"},
    QUESTION | {"id": 1},
    {"type": "draft", "text": "The first"},
    {"type": "question_answered", "id": 1},
    {"type": "send"},
    QUESTION | {"id": 2},
    {"type": "draft", "text": "The second"},
    QUESTION | {"id": 3},
    {"type": "send"},
    {"type": "error", "message": "", "terminal": True},
    {"type": "ignored", "text": "hm", "reason": "interrupted_by_speech"},
    {"type": "dictation", "on": True},
    {"type": "dictation", "on": False},
    {"type": "task", "text": "", "route": "look"},
    {"type": "stopped", "reason": "user input"},
    {"type": "task", "text": "Open mail", "route": "look"},
    {"type": "done", "answer": "Stuck: 'click' did nothing", "status": "stuck"},
    {"type": "session_state", "connected": True, "native_controls": True},
    {"type": "mic_state", "active": True},
]
SHOWN_TEXTS = """() => {
  const shown = [];
  for (const element of document.querySelectorAll("body *:not(script):not(#languages, #languages *)")) {
    for (const node of element.childNodes) if (node.nodeType === Node.TEXT_NODE) shown.push(node.data.trim());
    for (const name of ["alt", "aria-label", "placeholder", "title"]) shown.push(element.getAttribute(name) || "");
  }
  return shown.filter(Boolean);
}"""


def check_both_languages(page: Page, step: object) -> None:
    chinese = page.evaluate(SHOWN_TEXTS)
    page.click("#languages [lang=en]")
    english = page.evaluate(SHOWN_TEXTS)
    assert [text for text in english if CHINESE.search(text)] == [], step
    assert len(english) == len(chinese), step
    page.click("#languages [lang=zh]")
    assert page.evaluate(SHOWN_TEXTS) == chinese, step


def test_every_shown_text_changes_with_the_language() -> None:
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except Exception as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        for locale, language in (("zh-TW", "zh"), ("en-US", "en"), ("fr-FR", "en")):
            page = browser.new_page(locale=locale)
            page.route_web_socket("**/ws", lambda socket: None)
            page.route("**/*", lambda route: route.fulfill(path=CLIENT_HTML))
            page.goto("http://localhost/")
            assert page.get_attribute("html", "lang") == language
            page.click("#languages [lang=zh]")
            page.reload()
            assert page.get_attribute("html", "lang") == "zh"
        page.wait_for_function("ws.readyState === WebSocket.OPEN")
        check_both_languages(page, "opened")
        for event in EVENTS:
            if event["type"] == "draft":
                page.fill("#text", event["text"])
            elif event["type"] == "send":
                page.click("#send")
            else:
                page.evaluate(
                    "event => ws.onmessage({data: JSON.stringify(event)})", event
                )
            check_both_languages(page, event)
        for code in (1000, 4001):
            page.evaluate("code => ws.onclose({code})", code)
            check_both_languages(page, code)
        browser.close()
