"""Run with unittest and Playwright Chromium. No Voxt database or recordings."""

import runpy
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright


class DictationSelectionTest(unittest.TestCase):
    def test_exclude_app_after_changing_selection(self):
        review = runpy.run_path(str(Path(__file__).with_name("collect-dictations.py")))
        entries = [
            {"id": i, "app_name": name, "created_at_ms": 0, "audio_ms": 100}
            for i, name in enumerate(["Notes", "Notes", "Mail"])
        ]
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.route("**/*", lambda route: route.abort())
            page.route(
                "**/",
                lambda route: route.fulfill(
                    content_type="text/html", body=review["REVIEW_PAGE"]
                ),
            )
            page.route(
                "**/entries.json",
                lambda route: route.fulfill(
                    json={"entries": entries, "consent": "test"}
                ),
            )
            page.route(
                "**/pack",
                lambda route: route.fulfill(json={"count": 1, "path": "fixture.zip"}),
            )
            page.goto("http://127.0.0.1/")
            notes = page.locator("#apps label", has_text="Notes")
            page.click("#none")
            self.assertEqual(page.locator("#apps label.off").count(), 2)
            notes.click()
            self.assertEqual(page.locator(".entry input:checked").count(), 2)
            notes.click()
            page.locator(".entry input").first.check()
            self.assertEqual(page.locator("#apps label.off").count(), 1)
            notes.click()
            self.assertEqual(page.locator(".entry input:checked").count(), 0)
            page.click("#all")
            self.assertEqual(page.locator("#apps label.off").count(), 0)
            notes.click()
            page.fill("#alias", "fixture")
            page.check("#consent")
            with page.expect_request("**/pack") as request:
                page.click("#pack")
            self.assertEqual(request.value.post_data_json["ids"], [2])
            browser.close()
