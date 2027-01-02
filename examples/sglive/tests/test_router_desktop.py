"""Routing and fast dispatch of a single macOS Space operation."""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway import router
from gateway.executor.tabs import Tabs
from gateway.router import route_request
from gateway.session.gateway import Gateway
from patching import patched, unfocused_page


class DesktopRouterTest(unittest.IsolatedAsyncioTestCase):
    def test_only_local_mac_desktops_offer_one_tool(self) -> None:
        for desktop, macos, remote, platform, enabled in (
            (True, True, False, "darwin", True),
            (True, True, True, "darwin", False),
            (True, False, False, "win32", False),
            (False, False, False, "darwin", False),
        ):
            with (
                self.subTest(desktop=desktop, macos=macos, remote=remote),
                patch.object(router, "CLIENT", remote),
                patch.object(router.sys, "platform", platform),
            ):
                names = [
                    item["function"]["name"]
                    for item in router.router_tools(desktop, macos)
                ]
                self.assertEqual(names.count("manage_desktop"), int(enabled))
                self.assertFalse(
                    {"create_desktop", "switch_desktop", "delete_desktop"}.intersection(
                        names
                    )
                )
        self.assertNotIn(
            "manage_desktop",
            [item["function"]["name"] for item in router.STOP_DICTATION_TOOLS],
        )

    async def test_manage_desktop_routes_only_one_valid_operation(self) -> None:
        for operation, desktop, rest, expected in (
            ("switch", "2", "", {"action": "switch_desktop", "desktop": "2"}),
            (
                "switch",
                "previous",
                "",
                {"action": "switch_desktop", "desktop": "previous"},
            ),
            (
                "delete",
                "current",
                "",
                {"action": "delete_desktop", "desktop": "current"},
            ),
            ("delete", "3", "", {"action": "delete_desktop", "desktop": "3"}),
            ("create", "", "切换过去，然后打开 VS Code", {"action": "look"}),
            ("delete", "2", "then open Notes", {"action": "look"}),
            ("delete", "", "", None),
            ("delete", "next", "", None),
            ("switch", "0", "", None),
            ("create", "2", "", None),
            ("unknown", "1", "", None),
        ):
            function = {
                "name": "manage_desktop",
                "arguments": {"operation": operation, "desktop": desktop, "rest": rest},
            }
            message = {"tool_calls": [{"function": function}]}
            response = httpx.Response(200, json={"choices": [{"message": message}]})
            with (
                self.subTest(operation=operation, desktop=desktop, rest=rest),
                patch.multiple(router, DESKTOP=True, MACOS=True, CLIENT=False),
                patch.object(router.sys, "platform", "darwin"),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(lambda request: response)
                ) as client:
                    request = route_request(
                        client,
                        "https://example.org/v1",
                        "test",
                        "Manage a desktop",
                        [],
                        "",
                        "",
                    )
                    if expected is None:
                        with self.assertRaises(ValueError):
                            await request
                    else:
                        self.assertEqual(await request, expected)

    async def test_create_desktop_routes_to_the_target_display(self) -> None:
        gateway = Gateway()
        page = unfocused_page()
        page.manage_desktop.return_value = True
        page.desktop_display = MagicMock(return_value=9)
        gateway.tabs = Tabs([page])
        gateway.task_target = (MagicMock(display_id=7), object())
        gateway.executor = MagicMock()
        gateway.executor.allowed = AsyncMock(return_value=True)
        gateway.on_executor_event = AsyncMock()
        gateway.broadcast = AsyncMock()
        gateway.task_text = "帮我创建一个新的桌面"
        function = {
            "name": "manage_desktop",
            "arguments": {"operation": "create", "desktop": "", "rest": ""},
        }
        message = {"tool_calls": [{"function": function}]}
        response = httpx.Response(200, json={"choices": [{"message": message}]})
        try:
            with (
                patch.multiple(router, DESKTOP=True, MACOS=True, CLIENT=False),
                patch.object(router.sys, "platform", "darwin"),
                patched("session", "MACOS", True),
                patched("session", "CLIENT", False),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(lambda request: response)
                ) as client:
                    action = await route_request(
                        client,
                        "https://example.org/v1",
                        "test",
                        gateway.task_text,
                        [],
                        "",
                        "",
                    )
                await gateway.fast(action, 0)
        finally:
            await gateway.http.aclose()
        page.manage_desktop.assert_awaited_once_with(
            9,
            {"action": "create_desktop"},
            None,
            gateway.executor.may_act,
            gateway.executor.stopped,
        )
        page.act.assert_not_awaited()
        self.assertEqual(
            gateway.broadcast.await_args.args[0]["answer"], "已新建一个桌面。"
        )

    async def test_delete_desktop_resolves_current_and_respects_executor_gate(
        self,
    ) -> None:
        gateway = Gateway()
        page = unfocused_page()
        gateway.tabs = Tabs([page])
        gateway.task_target = (MagicMock(display_id=7), object())
        page.desktop_display = MagicMock(return_value=9)
        page.desktop_spaces = MagicMock()
        page.desktop_spaces.return_value.resolve.return_value = 2
        gateway.executor = MagicMock()
        gateway.executor.allowed = AsyncMock(return_value=False)
        gateway.on_executor_event = AsyncMock()
        try:
            with patched("session", "MACOS", True), patched("session", "CLIENT", False):
                await gateway.fast(
                    {"action": "delete_desktop", "desktop": "current"}, 0
                )
            action = gateway.executor.allowed.await_args.args[0]
            self.assertEqual(action, {"action": "delete_desktop", "desktop": 2})
            page.manage_desktop.assert_not_awaited()
        finally:
            await gateway.http.aclose()
