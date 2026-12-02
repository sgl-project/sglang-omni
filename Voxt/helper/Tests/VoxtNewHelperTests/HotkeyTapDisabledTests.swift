import CoreGraphics
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

// The event tap's disable handling (#4836): after repeated timeouts the
// helper must stop re-enabling the tap, or WindowServer freezes input.
final class HotkeyTapDisabledTests: XCTestCase {
    /// A HotkeyTap writing to a pipe, without a real event tap.
    private func makeTap() -> (HotkeyTap, Pipe) {
        let pipe = Pipe()
        let out = Writer(handle: pipe.fileHandleForWriting)
        let tap = HotkeyTap(out: out, front: FrontApps(out: out))
        tap.installTap = {}
        return (tap, pipe)
    }

    private func configure(_ tap: HotkeyTap) {
        _ = tap.configure(HotkeyConfigureParams(bindings: [
            Binding(id: "transcribe", modifiers: [.fn: .any], behavior: .tap),
        ], active: true))
    }

    private func stop(_ tap: HotkeyTap) {
        _ = tap.configure(HotkeyConfigureParams(bindings: [], active: false))
    }

    func testRepeatedTimeoutsGiveUpAndReportTheReason() {
        let (tap, pipe) = makeTap()
        _ = pipe // out.notify writes here; keep the read end open
        configure(tap)
        for i in 0..<4 {
            XCTAssertNotEqual(
                tap.handleTapDisabled(.tapDisabledByTimeout, nowMs: 1_000 + Double(i)),
                .giveUp,
                "gave up before the fifth timeout"
            )
        }
        XCTAssertEqual(tap.handleTapDisabled(.tapDisabledByTimeout, nowMs: 2_000), .giveUp)
        XCTAssertNotNil(tap.status().error, "the state must say why the tap is gone")
        stop(tap)
    }

    func testUserInputDisableDoesNotCountTowardTheCircuit() {
        let (tap, pipe) = makeTap()
        _ = pipe
        configure(tap)
        for _ in 0..<10 {
            XCTAssertEqual(tap.handleTapDisabled(.tapDisabledByUserInput, nowMs: 1_000), .reenableNow)
        }
        for i in 0..<4 {
            XCTAssertNotEqual(
                tap.handleTapDisabled(.tapDisabledByTimeout, nowMs: 1_100 + Double(i)),
                .giveUp,
                "user-input disables were counted toward the circuit"
            )
        }
        stop(tap)
    }
}
