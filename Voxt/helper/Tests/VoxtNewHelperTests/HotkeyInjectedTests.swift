import CoreGraphics
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

/// What the helper posts itself goes through the hotkey tap too. Nothing is
/// posted here: the tap's callback gets the events.
final class HotkeyInjectedTests: XCTestCase {
    private let deleteKey: UInt16 = 51

    private func makeTap() -> HotkeyTap {
        let out = Writer(handle: .nullDevice)
        let tap = HotkeyTap(out: out, front: FrontApps(out: out))
        tap.installTap = {}
        _ = tap.configure(HotkeyConfigureParams(bindings: [
            Binding(id: "delete", modifiers: [:], key: deleteKey, behavior: .tap),
            Binding(id: "cancel", modifiers: [:], key: 53, behavior: .tap),
            Binding(id: "mode.next/1", modifiers: [:], key: 48, behavior: .tap),
            Binding(id: "card.insert/1", modifiers: [:], key: 36, behavior: .tap),
            Binding(id: "card.copy/1", modifiers: [:], key: 8, behavior: .tap),
            Binding(id: "paste", modifiers: [.command: .any], key: 9, behavior: .tap),
        ], doubleTapMs: 60, longPressMs: 300, tapMaxMs: 1000, generation: 1))
        return tap
    }

    /// Whether the tap takes one of events for a shortcut and keeps it from the app.
    private func swallows(_ events: [CGEvent]) -> Bool {
        let tap = makeTap()
        return events.map { tap.handle($0.type, $0) }.contains(true)
    }

    /// The same keys as from a keyboard. (macOS does not let a mark be taken off an event.)
    private func pressed(_ events: [CGEvent]) throws -> [CGEvent] {
        try events.map { e in
            let key = CGKeyCode(e.getIntegerValueField(.keyboardEventKeycode))
            let plain = try XCTUnwrap(CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: e.type == .keyDown))
            plain.flags = e.flags
            return plain
        }
    }

    /// A key or a paste of Voxt must not start a recording when the user has
    /// a shortcut on that key, and must reach the app.
    func testVoxtsOwnKeysAreNoShortcut() throws {
        let posted: [(String, () -> [CGEvent])] = [
            ("a key", { keyEvents(self.deleteKey, flags: []) }), ("⌘V", { keyEvents(9, flags: .maskCommand) }),
            ("a task's paste", { TaskPaste.events(key: 9) }),
        ]
        for (what, events) in posted {
            XCTAssertEqual(events().count, 2, what)
            XCTAssertFalse(swallows(events()), what)
            XCTAssertTrue(swallows(try pressed(events())), "\(what), pressed by the user, is a shortcut")
        }
    }

    /// Escape stops a task of SGLive, Tab switches a recording's feature, and a
    /// waiting card takes Return and C: not when SGLive types them in an app.
    func testOnlyTheUsersKeysAreShortcuts() throws {
        for key: UInt16 in [53, 48, 36, 8] {
            XCTAssertFalse(swallows(try typed(key, by: InjectedEvent.sgliveMarker)), "key \(key)")
            XCTAssertTrue(swallows(try pressed(keyEvents(key, flags: []))), "key \(key), the user's")
            XCTAssertTrue(swallows(try typed(key, by: InjectedEvent.auralinkMarker)), "key \(key), another app's")
        }
    }

    /// What SGLive types while the user records a shortcut reaches its app.
    func testOnlyTheUsersKeysAreRecorded() throws {
        let tap = RecordTap(handler: { _ in true })
        for event in try typed(48, by: InjectedEvent.sgliveMarker) { XCTAssertNotNil(tap.handle(event.type, event)) }
        let press = try XCTUnwrap(pressed(keyEvents(48, flags: [])).first)
        XCTAssertNil(tap.handle(press.type, press), "the user's")
    }

    private func typed(_ key: UInt16, by mark: Int64) throws -> [CGEvent] {
        let events = try pressed(keyEvents(key, flags: []))
        events.forEach { $0.setIntegerValueField(.eventSourceUserData, value: mark) }
        XCTAssertTrue(events.allSatisfy { $0.getIntegerValueField(.eventSourceUserData) == mark })
        return events
    }
}
