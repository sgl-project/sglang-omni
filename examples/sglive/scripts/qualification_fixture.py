"""Small native desktop fixture with independently readable task state."""

import argparse
import json
import time
from pathlib import Path

import AppKit as A
import Foundation as F
import Quartz as Q

SCENARIOS = (
    "immediate",
    "delayed",
    "draft",
    "static",
    "workflow",
    "pure_wait",
    "mixed_wait",
    "interrupt",
    "stream",
)


class Fixture(F.NSObject):
    def animate_(self, timer):
        self.state["stage"] += 1
        color = (
            A.NSColor.systemGreenColor()
            if self.state["stage"] % 2
            else A.NSColor.systemBlueColor()
        )
        self.window.contentView().layer().setBackgroundColor_(color.CGColor())
        self.label.setStringValue_(f"Frame {self.state['stage']}")

    def write(self):
        if self.scenario not in ("static", "draft"):
            color = (
                A.NSColor.systemGreenColor()
                if self.state["stage"]
                else A.NSColor.systemBlueColor()
            )
            self.window.contentView().layer().setBackgroundColor_(color.CGColor())
        if self.scenario != "static":
            marker = (
                "SGLivePending"
                if self.state["pending"]
                else f"SGLiveStage{self.state['stage']}"
            )
            self.button.setTitle_(f"Advance {marker}")
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state))
        temporary.replace(self.path)

    def advance_(self, sender):
        self.state["clicks"] += 1
        if self.scenario in ("delayed", "mixed_wait", "interrupt"):
            self.state["pending"] = True
            F.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                0.15 if self.scenario == "delayed" else 0.8,
                self,
                "complete:",
                None,
                False,
            )
        else:
            self.state["stage"] += 1
            self.state["transition_ns"] = time.monotonic_ns()
        if self.scenario == "workflow":
            self.window.makeFirstResponder_(self.field)
        elif self.scenario not in ("static", "delayed", "mixed_wait", "interrupt"):
            self.label.setStringValue_("Complete")
        self.write()

    def complete_(self, timer):
        self.state["pending"] = False
        self.state["stage"] += 1
        self.state["transition_ns"] = time.monotonic_ns()
        self.label.setStringValue_("Complete")
        self.write()

    def controlTextDidChange_(self, notification):
        self.state["text"] = str(self.field.stringValue())
        if (
            self.scenario == "workflow"
            and self.state["stage"] == 1
            and self.state["text"] == "hello"
        ):
            self.state["stage"] = 2
            self.state["transition_ns"] = time.monotonic_ns()
            self.label.setStringValue_("Complete")
        self.write()

    def applicationDidFinishLaunching_(self, notification):
        self.window = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((100, 100), (900, 600)),
            A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskClosable,
            A.NSBackingStoreBuffered,
            False,
        )
        self.window.setTitle_("SGLive qualification")
        view = self.window.contentView()
        view.setWantsLayer_(True)
        instructions = {
            "immediate": "Press Advance once.",
            "delayed": "Press Advance and wait for completion.",
            "draft": "Press Advance once.",
            "static": "Press Advance once. The display stays unchanged.",
            "workflow": "Press Advance, then type hello in the field.",
            "pure_wait": "Wait for completion.",
            "mixed_wait": "Press Advance and wait for completion.",
            "interrupt": "Press Advance and wait for completion.",
            "stream": "Stream ownership diagnostic",
        }
        self.label = A.NSTextField.labelWithString_(instructions[self.scenario])
        self.label.setFrame_(((40, 170), (365, 26)))
        view.addSubview_(self.label)
        button = self.button = A.NSButton.alloc().initWithFrame_(((40, 125), (260, 32)))
        button.setTitle_("Advance")
        button.setTarget_(self)
        button.setAction_("advance:")
        view.addSubview_(button)
        self.field = A.NSTextField.alloc().initWithFrame_(((40, 65), (250, 26)))
        self.field.setDelegate_(self)
        view.addSubview_(self.field)
        self.window.center()
        self.window.makeKeyAndOrderFront_(None)
        A.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        rect = self.window.convertRectToScreen_(
            view.convertRect_toView_(button.frame(), None)
        )
        bounds = Q.CGDisplayBounds(Q.CGMainDisplayID())
        x = rect.origin.x + rect.size.width / 2
        y = bounds.size.height - (rect.origin.y + rect.size.height / 2)
        self.state["point"] = [
            round(x / bounds.size.width * 1000),
            round(y / bounds.size.height * 1000),
        ]
        self.write()
        if self.scenario == "stream":
            F.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                0.1, self, "animate:", None, True
            )
        if self.scenario == "pure_wait":
            self.state["pending"] = True
            self.write()
            F.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                8.0, self, "complete:", None, False
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyRegular)
    delegate = Fixture.alloc().init()
    delegate.path = args.state
    delegate.scenario = args.scenario
    delegate.state = {"stage": 0, "clicks": 0, "pending": False, "text": ""}
    app.setDelegate_(delegate)
    app.run()


if __name__ == "__main__":
    main()
