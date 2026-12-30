@testable import VoxtNewHelperKit
import XCTest

/// A chosen input that is the default input already starts unbound, on
/// the default input's fast path: binding it explicitly left a USB input
/// silent until two watchdog rebuilds moved the recording to the default
/// input, about 3 s after every start.
final class ChosenInputBindingTests: XCTestCase {
    func testChosenDefaultInputIsNotBound() {
        XCTAssertFalse(bindsChosenInput(73, defaultInput: 73))
    }

    func testChosenOtherInputIsBound() {
        XCTAssertTrue(bindsChosenInput(73, defaultInput: 41))
        XCTAssertTrue(bindsChosenInput(73, defaultInput: 0), "no default input: bind the chosen one")
    }

    func testChosenNonDefaultInputPrefersDirectReadWhenDefaultIsBluetooth() {
        // Explicit non-default mic (for example BuiltInMicrophoneDevice) while
        // macOS default input is a Bluetooth headset (#5406) tries DirectInputTap first.
        XCTAssertTrue(prefersDirectChosenInput(bound: true, defaultInputTransport: "bluetooth"))

        // Unbound (chosen input is already the system default) keeps the default path.
        XCTAssertFalse(prefersDirectChosenInput(bound: false, defaultInputTransport: "bluetooth"))

        // Non-Bluetooth or unknown default inputs keep their existing bound engine path.
        XCTAssertFalse(prefersDirectChosenInput(bound: true, defaultInputTransport: "builtin"))
        XCTAssertFalse(prefersDirectChosenInput(bound: true, defaultInputTransport: "usb"))
        XCTAssertFalse(prefersDirectChosenInput(bound: true, defaultInputTransport: "virtual"))
        XCTAssertFalse(prefersDirectChosenInput(bound: true, defaultInputTransport: nil))

        // After a watchdog timeout on a silent direct read, fall back to the bound engine.
        XCTAssertFalse(prefersDirectChosenInput(bound: true, defaultInputTransport: "bluetooth", allowDirect: false))
    }

    func testDirectInputRechecksTheCurrentRouteAndRate() {
        func needsRestart(_ defaultInput: UInt32?, rate: Double = 48000) -> Bool {
            directInputNeedsRestart(device: 73, defaultInput: defaultInput, initialRate: 48000, currentRate: rate)
        }
        XCTAssertTrue(needsRestart(41), "the default may have moved since the IOProc was chosen")
        XCTAssertFalse(needsRestart(73))
        XCTAssertFalse(needsRestart(0), "no default input to move to")
        XCTAssertFalse(needsRestart(nil), "a chosen input stays when the default moves")
        XCTAssertTrue(needsRestart(73, rate: 24000))
        XCTAssertTrue(needsRestart(nil, rate: 24000), "a pinned input also needs a new resampler")
        XCTAssertTrue(needsRestart(nil, rate: 0), "the original format cannot be verified")
    }
}
