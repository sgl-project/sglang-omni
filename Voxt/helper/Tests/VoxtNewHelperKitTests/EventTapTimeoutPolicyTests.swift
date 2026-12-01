@testable import VoxtNewHelperKit
import XCTest

// Backoff and circuit breaker for Voxt's #4836: a stale helper that
// re-enables on every kCGEventTapDisabledByTimeout freezes WindowServer.
final class EventTapTimeoutPolicyTests: XCTestCase {
    func testUserInputDisableReenablesImmediatelyWithoutCounting() {
        var policy = EventTapTimeoutPolicy(maxConsecutive: 3, windowMs: 60_000)
        XCTAssertEqual(policy.decide(nowMs: 1_000, byTimeout: false), .reenableNow)
        XCTAssertEqual(policy.consecutiveTimeouts, 0)
        XCTAssertEqual(policy.decide(nowMs: 1_100, byTimeout: false), .reenableNow)
    }

    func testFirstTimeoutReenablesImmediatelyThenBacksOff() {
        var policy = EventTapTimeoutPolicy(
            maxConsecutive: 5,
            windowMs: 60_000,
            baseBackoffMs: 250,
            maxBackoffMs: 10_000
        )
        XCTAssertEqual(policy.decide(nowMs: 0, byTimeout: true), .reenableNow)
        XCTAssertEqual(policy.decide(nowMs: 100, byTimeout: true), .reenableAfter(ms: 250))
        XCTAssertEqual(policy.decide(nowMs: 200, byTimeout: true), .reenableAfter(ms: 500))
        XCTAssertEqual(policy.decide(nowMs: 300, byTimeout: true), .reenableAfter(ms: 1_000))
    }

    func testCircuitOpensAfterMaxConsecutiveTimeoutsInWindow() {
        var policy = EventTapTimeoutPolicy(maxConsecutive: 3, windowMs: 60_000, baseBackoffMs: 100)
        XCTAssertEqual(policy.decide(nowMs: 0, byTimeout: true), .reenableNow)
        XCTAssertEqual(policy.decide(nowMs: 10, byTimeout: true), .reenableAfter(ms: 100))
        XCTAssertEqual(policy.decide(nowMs: 20, byTimeout: true), .giveUp)
        XCTAssertEqual(policy.decide(nowMs: 30, byTimeout: true), .giveUp)
    }

    func testWindowExpiryRestartsTheCount() {
        var policy = EventTapTimeoutPolicy(maxConsecutive: 3, windowMs: 1_000, baseBackoffMs: 100)
        XCTAssertEqual(policy.decide(nowMs: 0, byTimeout: true), .reenableNow)
        XCTAssertEqual(policy.decide(nowMs: 10, byTimeout: true), .reenableAfter(ms: 100))
        // Outside the window: count resets, first timeout is immediate again.
        XCTAssertEqual(policy.decide(nowMs: 2_000, byTimeout: true), .reenableNow)
        XCTAssertEqual(policy.consecutiveTimeouts, 1)
    }

    func testResetClearsTheCircuit() {
        var policy = EventTapTimeoutPolicy(maxConsecutive: 2, windowMs: 60_000)
        _ = policy.decide(nowMs: 0, byTimeout: true)
        _ = policy.decide(nowMs: 1, byTimeout: true) // giveUp
        policy.reset()
        XCTAssertEqual(policy.decide(nowMs: 2, byTimeout: true), .reenableNow)
    }

    func testBackoffIsCapped() {
        var policy = EventTapTimeoutPolicy(
            maxConsecutive: 20,
            windowMs: 60_000,
            baseBackoffMs: 1_000,
            maxBackoffMs: 3_000
        )
        _ = policy.decide(nowMs: 0, byTimeout: true) // immediate
        for i in 1...6 {
            let action = policy.decide(nowMs: Double(i), byTimeout: true)
            guard case .reenableAfter(let ms) = action else {
                XCTFail("expected backoff at step \(i), got \(action)")
                return
            }
            XCTAssertLessThanOrEqual(ms, 3_000)
        }
    }
}
