"""Run python -m tests.mic_run with Playwright Chromium. No devices or gateway needed."""

from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    client = Path(__file__).parents[1] / "client" / "index.html"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for pending in (False, True):
            page = browser.new_page()
            page.set_default_timeout(3000)
            sockets = []
            page.route_web_socket("**/ws", sockets.append)
            page.route("**/*", lambda route: route.fulfill(path=client))
            page.add_init_script(
                """
                const stream = new AudioContext().createMediaStreamDestination().stream;
                window.track = stream.getAudioTracks()[0];
                navigator.mediaDevices.getUserMedia = () => new Promise(resolve => {
                    window.grant = () => resolve(stream);
                });
            """
            )
            page.goto("http://localhost/")
            page.click("#mic")
            if not pending:
                page.evaluate("grant()")
                assert page.evaluate("track.readyState") == "live"
            sockets[0].close()
            page.wait_for_function("ws.readyState === WebSocket.CLOSED")
            if pending:
                page.evaluate("grant()")
            assert page.evaluate("track.readyState") == "ended"
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
