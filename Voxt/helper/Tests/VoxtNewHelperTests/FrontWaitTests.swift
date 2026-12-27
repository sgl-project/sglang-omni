import Foundation
@testable import VoxtNewHelper
@testable import VoxtNewHelperKit
import XCTest

/// The wait of screen.look and screen.act for the app that Voxt just brought back, with a front
/// that changes late.
final class FrontWaitTests: XCTestCase {
    /// Runs an act like ScreenAct.press: it waits for app 7, then posts. during
    /// runs 20 ms into the wait, and the front changes after `after` ms.
    private func act(after: Double, during: @escaping (PressGate) -> Void = { _ in }) throws -> (result: ScreenActResult?, posts: Int, ms: Double) {
        let gate = PressGate()
        gate.watch(true)
        var result: ScreenActResult?, posts = 0, acted = false
        try gate.begin("a") { result = $0 }
        let t0 = monotonicMs()
        let there = FrontApps.comes({ $0 == 7 }, now: {
            if !acted, monotonicMs() - t0 > 20 {
                acted = true
                during(gate)
            }
            return monotonicMs() - t0 < after ? 1 : 7
        }, goOn: { gate.stopped("a") == nil })
        let took = monotonicMs() - t0
        if there {
            gate.finish("a", gate.post("a", via: ScreenVia.ax) { posts += 1 } ?? ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.ax))
        } else {
            gate.finish("a", ScreenActResult(.anotherView))
        }
        return (result, posts, took)
    }

    func testAnAppThatIsInFrontIsPressedAtOnce() throws {
        let got = try act(after: 0)
        XCTAssertEqual(got.posts, 1)
        XCTAssertLessThan(got.ms, 20)
    }

    func testAnAppThatComesLateIsPressedOnce() throws {
        let got = try act(after: 60)
        XCTAssertEqual(got.result?.result, ScreenOutcome.done)
        XCTAssertEqual(got.posts, 1)
    }

    func testAnAppThatNeverComesIsNotPressed() throws {
        let got = try act(after: .infinity)
        XCTAssertEqual(got.result?.result, ScreenOutcome.viewChanged)
        XCTAssertEqual(got.posts, 0)
        XCTAssertGreaterThanOrEqual(got.ms, FrontApps.lateMs)
    }

    func testAStopOrTheUsersInputEndsTheWait() throws {
        let stopped = try act(after: 150) { XCTAssertTrue($0.cancel("a")) }
        XCTAssertEqual(stopped.result?.reason, ScreenReason.cancelled)
        let input = try act(after: 150) { XCTAssertTrue($0.userInput()) }
        XCTAssertEqual(input.result?.reason, ScreenReason.userInput)
        for got in [stopped, input] {
            XCTAssertEqual(got.posts, 0)
            XCTAssertLessThan(got.ms, 140, "it does not wait for the app")
        }
    }
}
