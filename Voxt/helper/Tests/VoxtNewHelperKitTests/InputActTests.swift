import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// Held keys and opened apps against a stop, the user's input and the clock.
final class InputActTests: XCTestCase {
    /// A clock that moves only as an act sleeps; at runs once its time has come.
    private final class Fake: @unchecked Sendable {
        var time = 0.0
        var events: [String] = []
        var answers: [ScreenActResult] = []
        var at: [(ms: Double, run: () -> Void)] = []
        /// Whether macOS shows a dialog of its own.
        var asks = false

        var clock: ActClock {
            ActClock(now: { self.time }, sleep: { ms in
                self.time += ms
                while let next = self.at.first, next.ms <= self.time {
                    self.at.removeFirst()
                    next.run()
                }
            })
        }
    }

    private func begin() throws -> (Fake, PressGate) {
        let fake = Fake(), gate = PressGate(prompt: { fake.asks })
        gate.watch(true)
        try gate.begin("job") { fake.answers.append($0) }
        return (fake, gate)
    }

    private func hold(_ fake: Fake, _ gate: PressGate, ms: Double, check: @escaping () -> ScreenMiss? = { nil }) async {
        let r = await InputAct.hold("job", gate, ms: ms, clock: fake.clock, down: { fake.events.append("down \(fake.time)") },
                                    up: { fake.events.append("up \(fake.time)") }, check: { check() })
        // The caller compares the screen now, so the keys must be up already.
        XCTAssertEqual(fake.events.filter { $0.hasPrefix("down") }.count, fake.events.filter { $0.hasPrefix("up") }.count)
        gate.finish("job", r)
    }

    private let done = ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.key)

    func testATapAndAHold() async throws {
        for ms in [0.0, 250, 3000] {
            let (fake, gate) = try begin()
            await hold(fake, gate, ms: ms)
            XCTAssertEqual(fake.events, ["down 0.0", "up \(ms)"])
            XCTAssertEqual(fake.answers, [done])
        }
    }

    func testACancelLetsTheKeyGoAtOnce() async throws {
        let (fake, gate) = try begin()
        fake.at = [(100, { XCTAssertTrue(gate.cancel("job")); fake.events.append("cancelled") })]
        await hold(fake, gate, ms: 3000)
        XCTAssertEqual(fake.events, ["down 0.0", "up 100.0", "cancelled"])
        XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
        XCTAssertEqual(fake.time, 100)
    }

    func testTheUsersInputAndTheHelpersExitLetTheKeyGo() async throws {
        for stop in [{ (g: PressGate) in _ = g.userInput() }, { $0.watch(false) }, { $0.close() }] {
            let (fake, gate) = try begin()
            fake.at = [(150, { stop(gate) })]
            await hold(fake, gate, ms: 3000)
            XCTAssertEqual(fake.events.count, 2)
            XCTAssertLessThanOrEqual(fake.time, 200)
            XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
        }
    }

    func testAnotherWindowLetsTheKeyGo() async throws {
        let (fake, gate) = try begin()
        await hold(fake, gate, ms: 3000, check: { fake.time >= 200 ? .anotherView : nil })
        XCTAssertEqual(fake.events, ["down 0.0", "up 200.0"])
        XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
        XCTAssertEqual(fake.answers.map(\.reason), [nil])
    }

    /// The picture before the key takes a while, so a password field can have the focus by then.
    func testSecureInputPostsNothingOrLetsTheKeyGo() async throws {
        for (secure, events, result) in [(50.0, [], ScreenOutcome.failed), (250.0, ["down 100.0", "up 300.0"], ScreenOutcome.unsure)] {
            let (fake, gate) = try begin()
            let miss = { fake.time >= secure ? ScreenMiss.secure : nil }
            let r = await InputAct.press("job", gate, ms: 3000, clock: fake.clock, check: { miss() }, before: { fake.time += 100 },
                                         down: { fake.events.append("down \(fake.time)") }, up: { fake.events.append("up \(fake.time)") },
                                         held: { miss() })
            XCTAssertEqual(fake.events, events)
            XCTAssertEqual(r.result, result)
        }
    }

    /// Such a dialog need not be in front, so the window stays the same.
    func testADialogOfMacOSLetsTheKeyGo() async throws {
        var (fake, gate) = try begin()
        fake.at = [(150, { fake.asks = true })]
        await hold(fake, gate, ms: 3000)
        XCTAssertEqual(fake.events, ["down 0.0", "up 200.0"])
        XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
        XCTAssertEqual(fake.answers.map(\.reason), [ScreenReason.systemPrompt])
        (fake, gate) = try begin()
        fake.asks = true
        await hold(fake, gate, ms: 100)
        await open(fake, gate, opened: { .success(7) }, front: { 7 })
        XCTAssertEqual(fake.events, [])
        XCTAssertEqual(fake.answers, [ScreenActResult(.systemPrompt)])
        XCTAssertEqual(fake.answers.first?.reason, ScreenReason.systemPrompt)
    }

    /// macOS can ask before it lets an app start.
    func testADialogOfMacOSEndsTheWaitForAnApp() async throws {
        let (fake, gate) = try begin()
        fake.at = [(500, { fake.asks = true })]
        await open(fake, gate, opened: { nil }, front: { 1 })
        XCTAssertEqual(fake.time, 500)
        XCTAssertEqual(fake.events, ["open"])
        XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
        XCTAssertEqual(fake.answers.map(\.reason), [ScreenReason.systemPrompt])
    }

    func testNoKeyGoesDownAfterAStop() async throws {
        for stop in [{ (g: PressGate) in _ = g.cancel("job") }, { _ = $0.userInput() }, { $0.watch(false) }, { $0.close() }] {
            let (fake, gate) = try begin()
            stop(gate)
            await hold(fake, gate, ms: 100)
            XCTAssertEqual(fake.events, [])
            XCTAssertEqual(fake.answers.count, 1)
            XCTAssertNotEqual(fake.answers.first?.result, ScreenOutcome.unsure)
        }
    }

    func testAnActWaitsUntilVoxtsPanelGivesTheKeyboardBack() async throws {
        let cases: [(back: Double, cancel: Double?, then: ScreenMiss?, miss: ScreenMiss?, time: Double)] = [
            (0, nil, nil, nil, 0), (100, nil, nil, nil, 100), (100, nil, .relabelled, .relabelled, 100),
            (1000, nil, nil, .voxtFocus, 300), (1000, 50, nil, .voxtFocus, 50),
        ]
        for c in cases {
            let (fake, gate) = try begin()
            if let ms = c.cancel { fake.at = [(ms, { XCTAssertTrue(gate.cancel("job")) })] }
            let miss = await InputAct.ready("job", gate, clock: fake.clock) { fake.time < c.back ? .voxtFocus : c.then }
            XCTAssertEqual(miss, c.miss)
            XCTAssertEqual(fake.time, c.time)
        }
    }

    private func open(_ fake: Fake, _ gate: PressGate, opened: @escaping () -> Result<Int, ScreenMiss>?, front: @escaping () -> Int?) async {
        gate.finish("job", await InputAct.open("job", gate, clock: fake.clock, start: { fake.events.append("open") }, opened: opened, front: front))
    }

    func testOpeningWaitsUntilTheAppIsInFront() async throws {
        let (fake, gate) = try begin()
        await open(fake, gate, opened: { fake.time >= 1000 ? .success(7) : nil }, front: { fake.time >= 2000 ? 7 : 1 })
        XCTAssertEqual(fake.time, 2000)
        XCTAssertEqual(fake.answers, [ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.app)])
    }

    func testAnAppThatDoesNotCome() async throws {
        var (fake, gate) = try begin()
        await open(fake, gate, opened: { .success(7) }, front: { 1 })
        XCTAssertEqual(fake.time, 12_000)
        XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
        (fake, gate) = try begin()
        await open(fake, gate, opened: { .failure(.notOpened) }, front: { 1 })
        XCTAssertEqual(fake.answers, [ScreenActResult(.notOpened)])
        (fake, gate) = try begin()
        fake.at = [(500, { XCTAssertTrue(gate.cancel("job")) })]
        await open(fake, gate, opened: { nil }, front: { 1 })
        XCTAssertEqual(fake.time, 500)
        XCTAssertEqual(fake.answers.map(\.result), [ScreenOutcome.unsure])
    }
}
