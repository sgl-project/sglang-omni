"""Exercise the browser executor against synthetic frames and scripted model output."""

import io
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

from gateway import executor
from gateway.dialogue import PanelChange, compare_panel
from gateway.executor import Executor, Tabs
from PIL import Image, ImageDraw


def frame(text: str = "", motion: bool = False) -> bytes:
    image = Image.new("RGB", (1280, 800), "white")
    draw = ImageDraw.Draw(image)
    if text:
        draw.rectangle((440, 365, 840, 435), outline="black", width=2)
        draw.text((512, 392), text, fill="black")
    if motion:
        draw.rectangle((0, 0, 160, 80), fill="black")
    output = io.BytesIO()
    image.save(output, "JPEG", quality=70)
    return output.getvalue()


async def reply(lines: str) -> AsyncIterator[str]:
    yield lines


class DialogueGuardTest(unittest.IsolatedAsyncioTestCase):
    def test_panel_changes_and_fallback(self) -> None:
        center = (640, 400)
        original = frame("Take the north path")
        self.assertIsNone(compare_panel(frame(), original, center))
        self.assertIsNone(compare_panel(original, frame(), (20, 400)))
        self.assertEqual(compare_panel(original, frame(), center), PanelChange.LOST)
        self.assertEqual(
            compare_panel(original, frame("Take the north path", True), center),
            PanelChange.UNCHANGED,
        )
        self.assertEqual(
            compare_panel(original, frame("Leave the station"), center),
            PanelChange.CHANGED,
        )

    def test_restyled_or_shifted_button_is_not_a_lost_target(self) -> None:
        def button(top: int, dark: bool = False) -> bytes:
            image = Image.new("RGB", (1280, 800), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle(
                (450, top, 830, top + 80),
                fill="black" if dark else "white",
                outline="white" if dark else "black",
                width=3,
            )
            draw.text((625, top + 32), "Next", fill="white" if dark else "black")
            output = io.BytesIO()
            image.save(output, "JPEG", quality=70)
            return output.getvalue()

        point = (640, 400)
        self.assertIsNone(compare_panel(button(360), button(360, dark=True), point))
        self.assertIsNone(compare_panel(button(360), button(370), point))
        # The top edge has moved within MIN_DISTANCE of the original click.
        self.assertIsNone(compare_panel(button(380), button(390), point))
        self.assertEqual(compare_panel(button(360), frame(), point), PanelChange.LOST)

    def test_click_near_top_of_tall_panel(self) -> None:
        def panel(text: str, top: int = 125) -> bytes:
            image = Image.new("RGB", (1280, 800), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((460, top, 1020, 330), outline="black", width=2)
            draw.text((640, 174), text, fill="black")
            output = io.BytesIO()
            image.save(output, "JPEG", quality=70)
            return output.getvalue()

        point = (742, 178)
        before = panel("Take the north path")
        after = panel("Leave the station")
        self.assertTrue(executor.looks_same(before, after))
        self.assertEqual(compare_panel(before, after, point), PanelChange.CHANGED)
        self.assertEqual(compare_panel(before, frame(), point), PanelChange.LOST)
        self.assertIsNone(compare_panel(panel("Too tall", top=60), frame(), point))

    async def test_progress_outside_a_static_button(self) -> None:
        page = AsyncMock()
        page.evaluate.return_value = False
        agent = Executor("offline", "scripted", Tabs([page]), AsyncMock(), AsyncMock())
        agent.may_act.set()
        shots = []
        for count in range(6):
            image = Image.open(io.BytesIO(frame("Add one")))
            if count:
                ImageDraw.Draw(image).rectangle(
                    (200, 90, 200 + count * 100, 150), fill="black"
                )
            output = io.BytesIO()
            image.save(output, "JPEG", quality=70)
            shots.append(output.getvalue())

        with (
            patch.object(agent, "snap", new_callable=AsyncMock),
            patch.object(agent, "read_target", return_value=("", False, False)),
            patch.multiple(
                executor,
                DIALOGUE_GUARD=True,
                DESKTOP=False,
                MACOS=False,
                SETTLE_S=0,
                STYLE="line",
            ),
            patch.object(agent, "screenshot", side_effect=shots),
            patch.object(
                agent,
                "deltas",
                side_effect=[
                    *(reply("click 500 500 Add one") for _ in range(5)),
                    reply("done Complete"),
                ],
            ) as model,
        ):
            self.assertEqual(await agent.run("Increase to five"), "Complete")
            self.assertEqual(page.mouse.click.await_count, 5)
            for call in model.call_args_list:
                self.assertNotIn("NO EFFECT", call.args[-1])

    async def test_button_click_batch_preserves_all_actions(self) -> None:
        page = AsyncMock()
        page.evaluate.return_value = True
        agent = Executor("offline", "scripted", Tabs([page]), AsyncMock(), AsyncMock())
        agent.may_act.set()
        with (
            patch.object(agent, "snap", new_callable=AsyncMock),
            patch.object(agent, "read_target", return_value=("", False, False)),
            patch.multiple(
                executor,
                DIALOGUE_GUARD=True,
                DESKTOP=False,
                MACOS=False,
                SETTLE_S=0,
                STYLE="line",
            ),
            patch.object(
                agent,
                "screenshot",
                side_effect=[frame("Add one"), frame("Add one", True)],
            ),
            patch.object(
                agent,
                "deltas",
                side_effect=[
                    reply("\n".join(["click 500 500 Add one"] * 4)),
                    reply("done Complete"),
                ],
            ) as model,
        ):
            self.assertEqual(await agent.run("Increase to four"), "Complete")
            self.assertEqual(page.mouse.click.await_count, 4)
            self.assertEqual(model.call_count, 2)

    async def test_lost_panel_only_blocks_a_repeat_in_the_same_request(self) -> None:
        page = AsyncMock()
        page.evaluate.return_value = False
        events = AsyncMock()
        agent = Executor("offline", "scripted", Tabs([page]), events, AsyncMock())
        agent.may_act.set()
        first = "click 500 500 Panel"
        repeat = "click 503 501 Another name"
        original = frame("Take the north path")
        absent = frame(motion=True)
        with (
            patch.object(agent, "snap", new_callable=AsyncMock),
            patch.object(agent, "read_target", return_value=("", False, False)),
            patch.multiple(
                executor,
                DIALOGUE_GUARD=True,
                DESKTOP=False,
                MACOS=False,
                SETTLE_S=0,
                STYLE="line",
            ),
            patch.object(
                agent,
                "screenshot",
                side_effect=[
                    original,
                    absent,
                    absent,
                    absent,
                    original,
                    absent,
                    absent,
                ],
            ),
            patch.object(
                agent,
                "deltas",
                side_effect=[
                    reply(first + "\n" + repeat),
                    reply(repeat),
                    reply(first),
                    reply("done New request"),
                    reply(first),
                    reply("click 800 200 Other control"),
                    reply("done New target"),
                ],
            ),
        ):
            await agent.run("Continue")
            self.assertEqual(page.mouse.click.await_count, 1)
            self.assertIn("Target changed", events.await_args.args[0]["answer"])
            self.assertEqual(await agent.run("Click here again"), "New request")
            self.assertEqual(page.mouse.click.await_count, 2)
            self.assertEqual(await agent.run("Continue elsewhere"), "New target")
            self.assertEqual(page.mouse.click.await_count, 4)
            page.mouse.click.assert_awaited_with(1024, 160)
