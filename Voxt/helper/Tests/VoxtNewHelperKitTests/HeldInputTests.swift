import CoreGraphics
import XCTest
@testable import VoxtNewHelperKit

/// What is released after a process that posts events was killed.
final class HeldInputTests: XCTestCase {
    private let agent = 700, user = 0
    private let w: UInt16 = 13, c: UInt16 = 8, command: UInt16 = 55, rightShift: UInt16 = 60

    private func after(_ events: (CGEventType, Int, UInt16, CGEventFlags)...) -> HeldInput.Release {
        var held = HeldInput(pid: agent)
        for (type, source, key, flags) in events { held.see(type, source: source, keyCode: key, flags: flags) }
        return held.release
    }

    func testReleasesWhatTheProcessHolds() {
        XCTAssertEqual(after((.keyDown, agent, w, []), (.leftMouseDown, agent, 0, [])), .init(keys: [w], button: true))
    }

    func testNothingIsLeftAfterItReleased() {
        XCTAssertEqual(after((.keyDown, agent, w, []), (.keyUp, agent, w, []), (.leftMouseDown, agent, 0, []), (.leftMouseUp, agent, 0, [])), .init())
    }

    /// Killed between the two halves of ⌘C, and of a click with ⌘.
    func testReleasesTheModifiersOfItsLastEvent() {
        XCTAssertEqual(after((.keyDown, agent, c, .maskCommand)), .init(keys: [c, command]))
        XCTAssertEqual(after((.leftMouseDown, agent, 0, .maskCommand), (.leftMouseUp, agent, 0, .maskCommand)), .init(keys: [command]))
        XCTAssertEqual(after((.keyDown, agent, c, .maskCommand), (.keyUp, agent, c, [])), .init())
        XCTAssertEqual(after((.leftMouseUp, agent, 0, .maskCommand), (.keyDown, user, w, []), (.keyUp, user, w, [])), .init())
    }

    func testLeavesWhatTheUserHolds() {
        XCTAssertEqual(after((.keyDown, user, w, []), (.leftMouseDown, user, 0, [])), .init())
        XCTAssertEqual(after((.keyDown, user, w, []), (.keyDown, agent, w, []), (.leftMouseDown, agent, 0, []), (.leftMouseDown, user, 0, [])), .init())
        XCTAssertEqual(after((.flagsChanged, user, rightShift, .maskShift), (.keyDown, agent, c, [.maskCommand, .maskShift])),
                       .init(keys: [c, command], flags: .maskShift))
    }

    func testTheUserLetsGo() {
        XCTAssertEqual(after((.flagsChanged, user, rightShift, .maskShift), (.flagsChanged, user, rightShift, []), (.keyDown, agent, c, .maskShift)),
                       .init(keys: [c, 56]))
    }

    /// Every event that changes what is held must reach the tap.
    func testWatchesBothHalves() {
        for type in [CGEventType.keyDown, .keyUp, .flagsChanged, .leftMouseDown, .leftMouseUp] {
            XCTAssertNotEqual(HeldInput.watched & (1 << CGEventMask(type.rawValue)), 0)
        }
    }
}
