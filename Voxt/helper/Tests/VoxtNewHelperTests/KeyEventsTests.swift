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
}
