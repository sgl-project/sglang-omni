"""Opening a Mac application by the name that the Finder shows."""

import asyncio
import os
import plistlib
import sys
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

if sys.platform != "darwin":
    pytest.skip("macOS application lookup", allow_module_level=True)

import Foundation
from gateway.desktop import macos
from gateway.desktop import macos_app_lookup as lookup
from gateway.executor.checks import Unanswered
from playwright.async_api import Error as PlaywrightError


@dataclass
class Applications:
    """An application folder, and what Foundation reports for each app in it."""

    root: Path
    names: dict[str, str] = field(default_factory=dict)
    flags: dict[str, dict[str, bool | str]] = field(default_factory=dict)

    def add(
        self,
        relative: str,
        display: str,
        info: dict[str, bool | str] | None = None,
        executable: bool = True,
    ) -> Path:
        path = self.root / relative
        path.mkdir(parents=True, exist_ok=True)
        binary = path / "exec"
        if executable:
            binary.write_text("test")
            binary.chmod(0o755)
        self.names[str(path)] = display
        self.flags[str(path)] = info or {}
        return path


def write_strings(app: Path, language: str, text: str) -> None:
    folder = app / "Contents/Resources" / f"{language}.lproj"
    folder.mkdir(parents=True)
    (folder / "InfoPlist.strings").write_text(text, encoding="utf-16")


def write_loctable(app: Path, names: dict[str, dict[str, str]]) -> None:
    folder = app / "Contents/Resources"
    folder.mkdir(parents=True)
    (folder / "InfoPlist.loctable").write_bytes(plistlib.dumps(names))


@pytest.fixture
def apps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Applications:
    folder = Applications(tmp_path / "Applications")
    folder.root.mkdir()

    def bundle(path: str) -> SimpleNamespace | None:
        if path not in folder.names:
            return None
        return SimpleNamespace(
            executablePath=lambda: str(Path(path) / "exec"),
            infoDictionary=lambda: folder.flags[path],
        )

    manager = SimpleNamespace(displayNameAtPath_=folder.names.get)
    foundation = SimpleNamespace(
        NSApplicationDirectory=1,
        NSUserDomainMask=2,
        NSLocalDomainMask=4,
        NSSystemDomainMask=8,
        NSSearchPathForDirectoriesInDomains=lambda *_: [
            str(folder.root),
            str(tmp_path / "missing"),
        ],
        NSFileManager=SimpleNamespace(defaultManager=lambda: manager),
        NSBundle=SimpleNamespace(bundleWithPath_=bundle),
        NSDictionary=Foundation.NSDictionary,
    )
    monkeypatch.setattr(lookup, "Foundation", foundation)
    return folder


def test_exact_display_name_and_subfolder(apps: Applications) -> None:
    path = apps.add("Utilities/zoom.us.app", "Zoom")
    assert lookup.find_app_by_display_name("zOoM") == os.path.realpath(path)
    assert lookup.find_app_by_display_name("Zoo") is None


@pytest.mark.parametrize("name", ["Zoom", "Zoom.app"])
def test_shown_filename_extension_still_matches(apps: Applications, name: str) -> None:
    """With Finder showing all filename extensions, no app was found by its name."""
    path = apps.add("zoom.us.app", "Zoom.app")
    assert lookup.find_app_by_display_name(name) == os.path.realpath(path)


@pytest.mark.parametrize(
    "shown, name",
    [
        ("Logic\u00a0Pro", "Logic Pro"),
        ("Reken\u00admachine", "Rekenmachine"),
        ("\u200e\u2068\u200fSiri\u2069", "Siri"),
        ("Kalkulac\u030cka", "Kalkula\u010dka"),
        ("Moniteur d\u2019activit\u00e9", "Moniteur d'activit\u00e9"),
        ("Palavras\u2011passe", "Palavras-passe"),
        ("Palavras\u2011passe", "Palavras\u2010passe"),
    ],
)
def test_plain_spelling_of_the_shown_name_still_matches(
    apps: Applications, shown: str, name: str
) -> None:
    """Logic Pro on a German Mac and Activity Monitor on a French one were not found."""
    path = apps.add("Localized.app", shown)
    assert lookup.find_app_by_display_name(name) == os.path.realpath(path)


def test_name_in_another_language_of_the_app_matches(apps: Applications) -> None:
    """微信 was not found on a Mac in English, where the Finder shows WeChat."""
    wechat = apps.add("WeChat.app", "WeChat")
    write_strings(wechat, "zh-Hans", 'CFBundleDisplayName = "微信";')
    write_strings(wechat, "en", 'CFBundleDisplayName = "WeChat";')
    settings = apps.add("System Settings.app", "System Settings")
    write_loctable(
        settings,
        {"en": {"CFBundleName": "Settings"}, "zh_CN": {"CFBundleName": "系统设置"}},
    )
    assert lookup.find_app_by_display_name("微信") == os.path.realpath(wechat)
    assert lookup.find_app_by_display_name("系统设置") == os.path.realpath(settings)
    assert lookup.find_app_by_display_name("钉钉") is None


def test_the_name_the_finder_shows_comes_before_another_language(
    apps: Applications,
) -> None:
    shown = apps.add("Notes.app", "备忘录")
    other = apps.add("Memo.app", "Memo")
    write_strings(other, "zh-Hans", 'CFBundleName = "备忘录";')
    assert lookup.find_app_by_display_name("备忘录") == os.path.realpath(shown)


def test_two_apps_with_the_name_in_another_language_are_not_guessed(
    apps: Applications,
) -> None:
    for name in ("First", "Second"):
        path = apps.add(f"{name}.app", name)
        write_strings(path, "zh-Hans", 'CFBundleName = "备忘录";')
    assert lookup.find_app_by_display_name("备忘录") is None


def test_symlink_deduplicates_but_distinct_matches_are_ambiguous(
    apps: Applications,
) -> None:
    first = apps.add("First.app", "Zoom")
    alias = apps.root / "Alias.app"
    alias.symlink_to(first, target_is_directory=True)
    apps.names[str(alias)] = "Zoom"
    apps.flags[str(alias)] = {}
    assert lookup.find_app_by_display_name("Zoom") == os.path.realpath(first)
    apps.add("Second.app", "Zoom")
    assert lookup.find_app_by_display_name("Zoom") is None


def test_nested_helpers_and_symlinks_to_them_are_excluded(
    apps: Applications,
) -> None:
    apps.add("Outer.app", "Outer")
    helper = apps.add("Outer.app/Contents/Helper.app", "Helper")
    alias = apps.root / "Alias.app"
    alias.symlink_to(helper, target_is_directory=True)
    apps.names[str(alias)] = "Helper"
    apps.flags[str(alias)] = {}
    assert lookup.find_app_by_display_name("Helper") is None


@pytest.mark.parametrize(
    "flags",
    [
        {"LSBackgroundOnly": True},
        {"LSBackgroundOnly": "1"},
        {"LSBackgroundOnly": "YES", "LSUIElement": True},
    ],
)
def test_background_apps_are_excluded(
    apps: Applications, flags: dict[str, bool | str]
) -> None:
    apps.add("Agent.app", "Agent", flags)
    assert lookup.find_app_by_display_name("Agent") is None


@pytest.mark.parametrize("value", [True, "1", "YES"])
def test_an_app_without_a_dock_icon_is_found_when_no_other_has_the_name(
    apps: Applications, value: bool | str
) -> None:
    """时间机器 was not found, because Time Machine.app sets LSUIElement."""
    path = apps.add("Time Machine.app", "时间机器", {"LSUIElement": value})
    assert lookup.find_app_by_display_name("时间机器") == os.path.realpath(path)


def test_an_app_with_a_dock_icon_comes_before_one_without(
    apps: Applications,
) -> None:
    apps.add("Zoom Agent.app", "Zoom", {"LSUIElement": True})
    path = apps.add("zoom.us.app", "Zoom")
    assert lookup.find_app_by_display_name("Zoom") == os.path.realpath(path)
    apps.add("Second.app", "Zoom")
    assert lookup.find_app_by_display_name("Zoom") is None


def test_two_apps_without_a_dock_icon_are_not_guessed(apps: Applications) -> None:
    apps.add("Siri.app", "Siri", {"LSUIElement": True})
    apps.add("Siri AI.app", "Siri", {"LSUIElement": True})
    assert lookup.find_app_by_display_name("Siri") is None


@pytest.mark.parametrize("value", ["0", "NO"])
def test_background_flags_turned_off_as_text_keep_the_app(
    apps: Applications, value: str
) -> None:
    """An app whose Info.plist turns these flags off as text was never found."""
    flags = {"LSUIElement": value, "LSBackgroundOnly": value}
    path = apps.add("Zoom.app", "Zoom", flags)
    assert lookup.find_app_by_display_name("Zoom") == os.path.realpath(path)


def test_invalid_executable_and_missing_app(apps: Applications) -> None:
    apps.add("Invalid.app", "Invalid", executable=False)
    assert lookup.find_app_by_display_name("Invalid") is None
    assert lookup.find_app_by_display_name("Missing") is None
    assert lookup.find_app_by_display_name("") is None


@pytest.mark.parametrize("name", ["名称' && *", "Audio/MIDI-configuratie"])
def test_punctuation_in_a_name_is_literal(apps: Applications, name: str) -> None:
    """Audio MIDI Setup was refused by its Dutch name because of the slash."""
    path = apps.add("Localized.app", name)
    assert lookup.find_app_by_display_name(name) == os.path.realpath(path)


def test_unreadable_folder_does_not_hide_other_apps(apps: Applications) -> None:
    """One folder without read permission made every display name lookup fail."""
    path = apps.add("Zoom.app", "Zoom")
    folder = apps.root / "Private"
    folder.mkdir()
    folder.chmod(0)
    found = lookup.find_app_by_display_name("Zoom")
    folder.chmod(0o700)
    assert found == os.path.realpath(path)


def test_incomplete_scan_never_guesses(apps: Applications, tmp_path: Path) -> None:
    apps.add("First.app", "Zoom")
    # The second application folder is a plain file, so listing it fails.
    (tmp_path / "missing").touch()
    assert lookup.find_app_by_display_name("Zoom") is None


class URL:
    def __init__(self, path: str) -> None:
        self.path = path

    def pathExtension(self) -> str:
        return self.path.rsplit(".", 1)[-1]


class Workspace:
    def __init__(self) -> None:
        self.app = SimpleNamespace(
            processIdentifier=lambda: 42, isTerminated=lambda: False
        )
        self.bundle_url: URL | None = None
        self.paths: dict[str, str] = {}
        self.candidates: list[str] = []
        self.opened: list[str] = []

    def frontmostApplication(self) -> SimpleNamespace:
        return self.app

    def URLForApplicationWithBundleIdentifier_(self, bundle: str) -> URL | None:
        return self.bundle_url

    def fullPathForApplication_(self, candidate: str) -> str | None:
        self.candidates.append(candidate)
        return self.paths.get(candidate)

    def openApplicationAtURL_configuration_completionHandler_(
        self,
        url: URL,
        config: SimpleNamespace,
        callback: Callable[[SimpleNamespace, None], None],
    ) -> None:
        self.opened.append(url.path)
        callback(self.app, None)


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch) -> Workspace:
    ws = Workspace()
    config = SimpleNamespace(setActivates_=lambda value: None)
    appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: ws),
        NSURL=SimpleNamespace(fileURLWithPath_=URL),
        NSWorkspaceOpenConfiguration=SimpleNamespace(configuration=lambda: config),
    )
    monkeypatch.setattr(macos, "AppKit", appkit)
    monkeypatch.setattr(macos.Q, "CFRunLoopRunInMode", lambda *_: None)
    return ws


async def nobody_took_over() -> None:
    pass


async def somebody_took_over() -> None:
    raise PlaywrightError("Action interrupted by user input")


def test_known_bundle_and_existing_name_take_precedence(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    def unexpected(name: str) -> None:
        pytest.fail("fallback should not run")

    monkeypatch.setattr(macos, "find_app_by_display_name", unexpected)
    workspace.bundle_url = URL("/Applications/TextEdit.app")
    asyncio.run(macos.open_app("TextEdit", nobody_took_over))
    assert workspace.opened == ["/Applications/TextEdit.app"]
    assert workspace.candidates == []
    workspace.bundle_url = None
    workspace.paths["MyApp"] = "/Applications/MyApp.app"
    asyncio.run(macos.open_app("My App", nobody_took_over))
    assert workspace.candidates == ["My App", "MyApp"]
    assert workspace.opened[-1] == "/Applications/MyApp.app"


def test_fallback_only_after_original_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    calls = []

    def find(name: str) -> str:
        calls.append(name)
        return "/Applications/zoom.us.app"

    monkeypatch.setattr(macos, "find_app_by_display_name", find)
    asyncio.run(macos.open_app("Zoom", nobody_took_over))
    assert workspace.candidates == ["Zoom"]
    assert calls == ["Zoom"]
    assert workspace.opened == ["/Applications/zoom.us.app"]


def test_no_match_preserves_not_found_error(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    monkeypatch.setattr(macos, "find_app_by_display_name", lambda name: None)
    with pytest.raises(PlaywrightError, match="Application not found"):
        asyncio.run(macos.open_app("Unknown", nobody_took_over))
    assert not workspace.opened


def test_an_app_that_opens_slowly_is_unsure_and_not_an_unknown_error(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    """The executor goes on after Unanswered; a bare TimeoutError ended the task."""
    callbacks = []
    monkeypatch.setattr(
        workspace,
        "openApplicationAtURL_configuration_completionHandler_",
        lambda url, config, callback: callbacks.append(callback),
    )
    monkeypatch.setattr(macos, "APP_OPEN_TIMEOUT_S", 0.02)
    workspace.paths["Big Game"] = "/Applications/Big Game.app"

    async def run() -> None:
        with pytest.raises(Unanswered, match="Big Game is still opening"):
            await macos.open_app("Big Game", nobody_took_over)
        # The answer still comes once the app has loaded.
        callbacks[0](workspace.app, None)
        await asyncio.sleep(0)

    asyncio.run(run())


def test_an_app_can_come_to_the_front_after_no_app_was_active(
    monkeypatch: pytest.MonkeyPatch, apps: Applications, workspace: Workspace
) -> None:
    """An empty foreground during launch reported failure before the app came forward."""
    path = apps.add("Sky Maps.app", "Sky Maps")
    write_strings(path, "zh-Hans", 'CFBundleDisplayName = "星光图册";')
    foreground = iter([None, workspace.app])
    monkeypatch.setattr(workspace, "frontmostApplication", lambda: next(foreground))
    asyncio.run(macos.open_app("星光图册", nobody_took_over))
    assert workspace.opened == [os.path.realpath(path)]


@pytest.mark.parametrize("front", [None, SimpleNamespace(processIdentifier=lambda: 7)])
def test_an_app_that_loads_long_before_it_comes_to_the_front_is_unsure(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace, front: SimpleNamespace | None
) -> None:
    """macOS answers at once for such an app, so the wait for the front is the one that ends."""
    monkeypatch.setattr(workspace, "frontmostApplication", lambda: front)
    monkeypatch.setattr(macos, "APP_FRONT_TIMEOUT_S", 0.02)
    workspace.paths["Big Game"] = "/Applications/Big Game.app"
    with pytest.raises(Unanswered, match="Big Game is open but has not come"):
        asyncio.run(macos.open_app("Big Game", nobody_took_over))
    assert workspace.opened == ["/Applications/Big Game.app"]


def test_an_app_that_quits_at_once_failed_to_open(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    """An app that crashed at its start was called open."""
    other = SimpleNamespace(processIdentifier=lambda: 7)
    monkeypatch.setattr(workspace, "frontmostApplication", lambda: other)
    workspace.app.isTerminated = lambda: True
    workspace.paths["Big Game"] = "/Applications/Big Game.app"
    with pytest.raises(PlaywrightError, match="quit right after") as failure:
        asyncio.run(macos.open_app("Big Game", nobody_took_over))
    assert not isinstance(failure.value, Unanswered)


def test_input_of_the_user_during_a_lookup_does_not_prevent_launch(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = SimpleNamespace(generation=0)
    page.pointer_bar = None
    page.foreground = lambda: None
    page.check = lambda target: None
    target = SimpleNamespace(generation=0)

    def find(name: str) -> str:
        page.monitor.generation += 1
        return "/Applications/zoom.us.app"

    monkeypatch.setattr(macos, "find_app_by_display_name", find)
    monkeypatch.setattr(macos, "user_holds_button", lambda: True)
    asyncio.run(page.act(target, {"action": "open_app", "name": "Zoom"}))
    assert workspace.opened == ["/Applications/zoom.us.app"]


def test_another_window_in_front_during_lookup_does_not_prevent_launch(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace
) -> None:
    """The app that the last request opened came to the front, and "open Zoom" was cancelled."""
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = SimpleNamespace(generation=0)
    page.pointer_bar = None
    target = SimpleNamespace(generation=0)
    front = [target]
    page.foreground = lambda: front[0]

    def check(expected: SimpleNamespace) -> None:
        if expected is not front[0]:
            raise PlaywrightError("Foreground window or display changed")

    def find(name: str) -> str:
        front[0] = SimpleNamespace(generation=0)
        return "/Applications/zoom.us.app"

    page.check = check
    monkeypatch.setattr(macos, "find_app_by_display_name", find)
    asyncio.run(page.act(target, {"action": "open_app", "name": "Zoom"}))
    assert workspace.opened == ["/Applications/zoom.us.app"]


def test_deadline_discards_partial_match(
    apps: Applications, monkeypatch: pytest.MonkeyPatch
) -> None:
    apps.add("Zoom.app", "Zoom")
    ticks = iter([0, 0, 0, 4])
    monkeypatch.setattr(
        lookup, "time", SimpleNamespace(monotonic=lambda: next(ticks, 4))
    )
    assert lookup.find_app_by_display_name("Zoom") is None


def test_deadline_while_reading_other_languages_finds_nothing(
    apps: Applications, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One app had the name, and the apps after it were not read."""
    for name in ("First", "Second"):
        path = apps.add(f"{name}.app", name)
        write_strings(path, "zh-Hans", 'CFBundleName = "备忘录";')
    now = [0]
    names = lookup.names_in_every_language

    def slow_names(path: str) -> set[str]:
        now[0] += 4
        return names(path)

    monkeypatch.setattr(lookup, "names_in_every_language", slow_names)
    monkeypatch.setattr(lookup, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert lookup.find_app_by_display_name("备忘录") is None


@pytest.mark.parametrize("reason", ["stop", "may_act"])
def test_interruption_during_lookup_prevents_launch(
    monkeypatch: pytest.MonkeyPatch, workspace: Workspace, reason: str
) -> None:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = SimpleNamespace(generation=0)
    page.pointer_bar = None
    page.foreground = lambda: None
    page.check = lambda target: None
    target = SimpleNamespace(generation=0)
    state = {"interrupted": False}
    stopped = SimpleNamespace(is_set=lambda: reason == "stop" and state["interrupted"])
    may_act = SimpleNamespace(
        is_set=lambda: reason != "may_act" or not state["interrupted"]
    )

    def find(name: str) -> str:
        state["interrupted"] = True
        return "/Applications/zoom.us.app"

    monkeypatch.setattr(macos, "find_app_by_display_name", find)
    with pytest.raises(PlaywrightError, match="interrupted by user"):
        asyncio.run(
            page.act(
                target,
                {"action": "open_app", "name": "Zoom"},
                stopped=stopped,
                may_act=may_act,
            )
        )
    assert not workspace.opened


@pytest.mark.parametrize(
    "still_ours, message",
    [
        (nobody_took_over, "lookup timed out"),
        (somebody_took_over, "interrupted by user"),
    ],
)
def test_lookup_timeout_never_launches_late_result(
    monkeypatch: pytest.MonkeyPatch,
    workspace: Workspace,
    still_ours: Callable[[], Awaitable[None]],
    message: str,
) -> None:
    gate = threading.Event()

    def find(name: str) -> str:
        gate.wait(1)
        return "/Applications/zoom.us.app"

    monkeypatch.setattr(macos, "find_app_by_display_name", find)
    monkeypatch.setattr(macos, "APP_LOOKUP_TIMEOUT_S", 0.02)

    async def run() -> None:
        try:
            with pytest.raises(PlaywrightError, match=message):
                await macos.open_app("Zoom", still_ours)
            assert not workspace.opened
        finally:
            gate.set()
        await asyncio.sleep(0.05)
        assert not workspace.opened

    asyncio.run(run())
