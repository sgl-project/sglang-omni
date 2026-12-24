import ApplicationServices
import XCTest
@testable import VoxtNewHelper

/// How a check tells "nothing is there" from "no answer". No app is asked here.
final class PressReaderTests: XCTestCase {
    private func reader(after seconds: Double, _ error: AXError) -> (PressReader, answered: Bool) {
        let reader = PressReader(goOn: { true })
        let answered = reader.ask {
            Thread.sleep(forTimeInterval: seconds)
            return error
        }
        return (reader, answered)
    }

    func testATimeoutIsNoAnswer() {
        let (busy, answered) = reader(after: Double(AXTree.timeout), .cannotComplete)
        XCTAssertFalse(answered)
        XCTAssertTrue(busy.unanswered, "a busy app must not pass for an empty place")
    }

    func testAnEmptyPlaceIsAnAnswer() {
        for error in [AXError.noValue, .cannotComplete, .notImplemented] {
            let (empty, answered) = reader(after: 0, error)
            XCTAssertFalse(answered)
            XCTAssertFalse(empty.unanswered, "\(error.rawValue)")
        }
        XCTAssertFalse(reader(after: Double(AXTree.timeout), .noValue).0.unanswered)
        XCTAssertTrue(reader(after: 0, .success).answered)
    }

    /// The hit test goes through ask too: a stopped act asks no app.
    func testAStoppedCheckHasNoAnswer() {
        let reader = PressReader(goOn: { false })
        XCTAssertNil(reader.hit(.zero))
        XCTAssertTrue(reader.unanswered)
        XCTAssertFalse(reader.ask { XCTFail("asked"); return .success })
    }
}
