import Foundation
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

/// hotkey.pause: while a shortcut is recorded, pressing the app's own keys
/// fires nothing, whatever kind of binding they are; after it, nothing
/// fires until every key was up.
final class HotkeyPauseTests: XCTestCase {
    private let option = RawFlags.option | 0x40 // the right one's device bit
    private let command = RawFlags.command | 0x10

    private final class Held: @unchecked Sendable {
        private let lock = NSLock()
        private var held = false
        var now: Bool {
            get { lock.withLock { held } }
            set { lock.withLock { held = newValue } }
        }
    }

    private let bindings = [
        Binding(id: "transcribe", modifiers: [.option: .right], behavior: .tap),
        Binding(id: "hold", modifiers: [.option: .right], behavior: .longPress),
        Binding(id: "ask", modifiers: [.command: .right], behavior: .doubleTap),
        Binding(id: "fn", modifiers: [.fn: .any], behavior: .tap),
        Binding(id: "note", modifiers: [.control: .any, .command: .any], key: 45, behavior: .tap),
        Binding(id: "mouse", modifiers: [:], button: 3, behavior: .tap),
    ]

    private func makeTap() -> (HotkeyTap, FileHandle, Held) {
        let pipe = Pipe()
        let out = Writer(handle: pipe.fileHandleForWriting)
        let tap = HotkeyTap(out: out, front: FrontApps(out: out))
        let held = Held()
        tap.installTap = {}
        tap.keysHeld = { held.now }
        let fd = pipe.fileHandleForReading.fileDescriptor
        _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)
        _ = tap.configure(HotkeyConfigureParams(sequence: 1, bindings: bindings, doubleTapMs: 60, longPressMs: 50, tapMaxMs: 1000))
        return (tap, pipe.fileHandleForReading, held)
    }

    /// What was sent within 0.15 s, the deferred taps and holds included.
    private func sent(_ tap: HotkeyTap, _ pipe: FileHandle) -> String {
        Thread.sleep(forTimeInterval: 0.1)
        tap.tick()
        Thread.sleep(forTimeInterval: 0.05)
        var buffer = [UInt8](repeating: 0, count: 65536)
        let n = read(pipe.fileDescriptor, &buffer, buffer.count)
        return n > 0 ? String(decoding: buffer[..<n], as: UTF8.self) : ""
    }

    /// Presses and releases every binding's keys; whether any was swallowed.
    private func pressAll(_ tap: HotkeyTap) -> Bool {
        var swallowed = false
        func feed(_ input: KeyInput) { if tap.decide(input) { swallowed = true } }
        for (key, flags) in [(UInt16(61), option), (54, command), (54, command), (63, RawFlags.secondaryFn)] {
            feed(.flagsChanged(keyCode: key, flags: flags, t: monotonicMs()))
            feed(.flagsChanged(keyCode: key, flags: 0, t: monotonicMs()))
        }
        let chord = RawFlags.control | 0x1 | RawFlags.command | 0x8
        feed(.keyDown(keyCode: 45, flags: chord, isRepeat: false, t: monotonicMs()))
        feed(.keyUp(keyCode: 45, flags: chord, t: monotonicMs()))
        feed(.mouseDown(button: 3, flags: 0, t: monotonicMs()))
        feed(.mouseUp(button: 3, t: monotonicMs()))
        return swallowed
    }

    private func wait(_ tap: HotkeyTap) { Thread.sleep(forTimeInterval: 0.1) }

    func testPausedKeysFireNothingAndPass() {
        let (tap, pipe, _) = makeTap()
        XCTAssertTrue(pressAll(tap), "the bindings' keys are not judged at all")
        XCTAssertTrue(sent(tap, pipe).contains("note"), "the bindings fire nothing before the pause")
        tap.pause(HotkeyPauseParams(paused: true, sequence: 1))
        XCTAssertFalse(pressAll(tap), "a paused key was swallowed")
        XCTAssertEqual(sent(tap, pipe), "")
    }

    func testPauseHoldsOverANewConfiguration() {
        let (tap, pipe, _) = makeTap()
        tap.pause(HotkeyPauseParams(paused: true, sequence: 1))
        _ = tap.configure(HotkeyConfigureParams(sequence: 2, bindings: [])) // the tap goes
        _ = tap.configure(HotkeyConfigureParams(sequence: 3, bindings: bindings, doubleTapMs: 60, longPressMs: 50, tapMaxMs: 1000))
        XCTAssertFalse(pressAll(tap))
        XCTAssertEqual(sent(tap, pipe), "")
    }

    /// The key that ended the recording, held on and then released, starts
    /// nothing; pressed again, it does.
    func testResumesOnceEveryKeyIsUp() {
        let (tap, pipe, held) = makeTap()
        tap.pause(HotkeyPauseParams(paused: true, sequence: 1))
        held.now = true
        _ = tap.decide(.flagsChanged(keyCode: 61, flags: option, t: monotonicMs()))
        tap.pause(HotkeyPauseParams(paused: false, sequence: 2))
        XCTAssertEqual(sent(tap, pipe), "", "holding it on fired")
        _ = tap.decide(.flagsChanged(keyCode: 61, flags: 0, t: monotonicMs()))
        held.now = false
        XCTAssertEqual(sent(tap, pipe), "", "its release fired")
        wait(tap)
        _ = pressAll(tap)
        XCTAssertTrue(sent(tap, pipe).contains("transcribe"), "nothing fires after the recording")
    }

    /// Requests land out of order: a resume older than the pause in effect
    /// changes nothing, and a pause during the wait wins.
    func testLatestRequestWins() {
        let (tap, pipe, held) = makeTap()
        tap.pause(HotkeyPauseParams(paused: true, sequence: 3))
        tap.pause(HotkeyPauseParams(paused: false, sequence: 2))
        wait(tap)
        _ = pressAll(tap)
        XCTAssertEqual(sent(tap, pipe), "")
        held.now = true
        tap.pause(HotkeyPauseParams(paused: false, sequence: 4))
        tap.pause(HotkeyPauseParams(paused: true, sequence: 5))
        held.now = false
        wait(tap)
        _ = pressAll(tap)
        XCTAssertEqual(sent(tap, pipe), "")
    }
}
