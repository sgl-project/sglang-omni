import CoreGraphics
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

/// The events of one posted key press; nothing is posted here.
final class KeyEventsTests: XCTestCase {
    func testKeyUpReleasesTheModifiers() {
        let events = keyEvents(9, flags: [.maskCommand, .maskShift])
        XCTAssertEqual(events.map(\.type), [.keyDown, .keyUp])
        XCTAssertEqual(events.map(\.flags), [[.maskCommand, .maskShift], []])
        XCTAssertTrue(events.allSatisfy { $0.getIntegerValueField(.eventSourceUserData) == InjectedEvent.marker })
    }

    /// macOS knows Control+Right (the next Space) and F11 only with the marks of these keys.
    func testKeysKeepTheirOwnMarks() {
        XCTAssertEqual(keyEvents(124, flags: .maskControl).map(\.flags), [[.maskControl, .maskSecondaryFn, .maskNumericPad], []])
        XCTAssertEqual(keyEvents(103, flags: []).map(\.flags), [.maskSecondaryFn, []])
        XCTAssertEqual(keyEvents(0, flags: .maskCommand).map(\.flags), [.maskCommand, []])
    }

    /// A new event has the fn key that the user holds, which made Command+C another shortcut.
    func testTheUsersFnKeyMarksNoOtherKey() {
        let held: CGEventFlags = [.maskSecondaryFn, .maskCommand, .maskShift]
        for key: UInt16 in [0, 8, 36, 49, 51] { XCTAssertEqual(ownMarks(key, of: held), []) }
        // F5, F1, Home, forward delete, F2, the arrows
        for key: UInt16 in [96, 122, 115, 117, 120, 123, 126] { XCTAssertEqual(ownMarks(key, of: held), .maskSecondaryFn) }
    }
}
