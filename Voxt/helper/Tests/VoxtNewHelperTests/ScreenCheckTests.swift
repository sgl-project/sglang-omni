import XCTest
@testable import VoxtNewHelper

final class ScreenCheckTests: XCTestCase {
    /// macOS can keep a capture waiting; the act goes on without its picture.
    func testAnAnswerThatDoesNotComeIsNotWaitedFor() {
        struct Failed: Error {}
        let quick: Int? = waitFor(5000) { 7 }
        let failed: Int? = waitFor(5000) { throw Failed() }
        let (never, end) = AsyncStream<Int>.makeStream()
        let late: Int? = waitFor(10) {
            for await n in never { return n }
            return 0
        }
        end.finish()
        XCTAssertEqual(quick, 7)
        XCTAssertNil(failed)
        XCTAssertNil(late)
    }
}
