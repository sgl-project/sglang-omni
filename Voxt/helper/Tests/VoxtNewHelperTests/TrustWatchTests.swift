import Foundation
@testable import VoxtNewHelper
import XCTest

/// A tap of the helper goes when the user takes Accessibility away.
final class TrustWatchTests: XCTestCase {
    func testLostIsCalledOnce() {
        let trust = Trust()
        let lost = expectation(description: "lost")
        lost.assertForOverFulfill = true
        let watch = TrustWatch(every: .milliseconds(5), trusted: { trust.now() }, lost: { lost.fulfill() })
        wait(for: [trust.asked])
        trust.end()
        wait(for: [lost], timeout: 5)
        let later = expectation(description: "a few turns later")
        DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(50)) { later.fulfill() }
        wait(for: [later], timeout: 5)
        withExtendedLifetime(watch) {}
    }

    func testAnEndedWatchIsQuiet() {
        let trust = Trust()
        let lost = expectation(description: "lost")
        lost.isInverted = true
        var watch: TrustWatch? = TrustWatch(every: .milliseconds(5), trusted: { trust.now() }, lost: { lost.fulfill() })
        wait(for: [trust.asked])
        withExtendedLifetime(watch) {}
        watch = nil
        trust.end()
        wait(for: [lost], timeout: 0.05)
    }
}

private final class Trust: @unchecked Sendable {
    let asked = XCTestExpectation(description: "asked while trusted")
    private let lock = NSLock()
    private var trusted = true

    init() { asked.assertForOverFulfill = false }

    func now() -> Bool {
        asked.fulfill()
        return lock.withLock { trusted }
    }

    func end() { lock.withLock { trusted = false } }
}
