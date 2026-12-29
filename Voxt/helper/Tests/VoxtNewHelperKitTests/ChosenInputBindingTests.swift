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

    func testInputBesideABluetoothOutputStartsDirectly() {
        for input in ["builtin", "usb"] {
            XCTAssertTrue(startsDirectly(input: input, output: "bluetooth", restarting: false))
            XCTAssertFalse(startsDirectly(input: input, output: "bluetooth", restarting: true), "the watchdog moves on to an engine")
            XCTAssertFalse(startsDirectly(input: input, output: "builtin", restarting: false))
        }
        XCTAssertFalse(startsDirectly(input: "bluetooth", output: "bluetooth", restarting: false))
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
