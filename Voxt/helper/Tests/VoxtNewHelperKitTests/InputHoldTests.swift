import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// InputHold's rules on a pretend Core Audio and a timer the test fires.
final class InputHoldTests: XCTestCase {
    final class Inputs: InputHoldHardware, @unchecked Sendable {
        var holdable: Set<UInt32> = []
        var refuse = false
        var running: Set<UInt32> = []
        var calls: [String] = []

        func holdable(_ d: UInt32) -> Bool { holdable.contains(d) }
        func start(_ d: UInt32) -> Bool {
            calls.append("start \(d)")
            guard !refuse else { return false }
            running.insert(d)
            return true
        }
        func stop(_ d: UInt32) {
            calls.append("stop \(d)")
            running.remove(d)
        }
    }

    final class Timers: @unchecked Sendable {
        var set: [(seconds: TimeInterval, action: @Sendable () -> Void)] = []
        var cancelled: Set<Int> = []

        var timer: HoldTimer {
            { [self] seconds, action in
                let i = set.count
                set.append((seconds, action))
                return { [self] in cancelled.insert(i) }
            }
        }
        /// Fires timer i, cancelled or not: a cancel can lose the race.
        func fire(_ i: Int) { set[i].action() }
    }

    let airpods: UInt32 = 73
    let usb: UInt32 = 41
    let inputs = Inputs()
    let timers = Timers()
    lazy var hold = InputHold(hardware: inputs, timer: timers.timer)

    override func setUp() {
        inputs.holdable = [airpods]
    }

    /// A recording on d stops and keeps its engine, as CaptureRun does: the
    /// engine's stop is noted among the hardware's calls.
    func park(_ d: UInt32, seconds: Double) {
        hold.parked(on: d, seconds: seconds) { inputs.calls.append("engine stops") }
    }

    func testAParkedBluetoothInputIsHeldUntilItsDeadline() {
        park(airpods, seconds: 20)
        XCTAssertEqual(hold.held, airpods)
        XCTAssertEqual(timers.set.map(\.seconds), [20])
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops"], "the IOProc runs before the engine stops: the input never closes in between")
        timers.fire(0)
        XCTAssertNil(hold.held)
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops", "stop 73"])
    }

    func testNoSecondsOrAnotherKindOfInputIsNotHeld() {
        park(airpods, seconds: 0)
        park(usb, seconds: 20)
        park(airpods, seconds: .infinity)
        XCTAssertNil(hold.held)
        XCTAssertEqual(inputs.calls, ["engine stops", "engine stops", "engine stops"],
                       "0 from the app: no hold; a USB microphone, or a headset below 44.1 kHz: no hold; a time without end: no hold. The engine stops all the same")
        XCTAssertTrue(timers.set.isEmpty)
    }

    func testTheNextRecordingReadDirectlyKeepsTheHoldAndItsStopSetsANewDeadline() {
        park(airpods, seconds: 20)
        XCTAssertTrue(hold.claim(airpods))
        XCTAssertEqual(timers.cancelled, [0])
        timers.fire(0)
        XCTAssertEqual(hold.held, airpods, "the first deadline is over: the recording runs")
        park(airpods, seconds: 20)
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops", "engine stops"], "one IOProc through both recordings")
        timers.fire(1)
        XCTAssertNil(hold.held)
    }

    func testAnEngineOnAnyInputEndsTheHold() {
        park(airpods, seconds: 20)
        XCTAssertFalse(hold.claim(usb))
        XCTAssertNil(hold.held, "no engine is built while the hold runs, on the held input or another")
        XCTAssertEqual(inputs.running, [])
    }

    func testAMeetingAfterADictationReadsTheHeldInputAndLeavesNoHold() {
        park(airpods, seconds: 20)
        XCTAssertTrue(hold.claim(airpods), "a meeting asks for no hold, yet reads the held input directly: an engine opened right after the hold ends loses audio")
        XCTAssertEqual(timers.cancelled, [0], "and the dictation's deadline cannot end it during the meeting")
        timers.fire(0)
        XCTAssertEqual(hold.held, airpods)
        park(airpods, seconds: 0)
        XCTAssertNil(hold.held, "its stop leaves no hold")
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops", "stop 73", "engine stops"])
        XCTAssertEqual(timers.set.count, 1)
    }

    func testARecordingThatDoesNotParkEndsTheHold() {
        park(airpods, seconds: 20)
        XCTAssertTrue(hold.claim(airpods))
        hold.release()
        XCTAssertNil(hold.held, "the input failed or the job was cancelled: no deadline would end it")
        XCTAssertEqual(inputs.running, [])
    }

    func testAnInputThatIsNoLongerHoldableIsLetGo() {
        park(airpods, seconds: 20)
        XCTAssertTrue(hold.claim(airpods))
        inputs.holdable = []
        park(airpods, seconds: 20)
        XCTAssertNil(hold.held, "the headset fell back to its call mode")
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops", "stop 73", "engine stops"])
    }

    func testAHoldEndsWithItsOwner() {
        var owned: InputHold? = InputHold(hardware: inputs, timer: timers.timer)
        owned?.parked(on: airpods, seconds: 20) {}
        XCTAssertEqual(inputs.running, [airpods])
        owned = nil
        XCTAssertEqual(inputs.running, [], "no IOProc outlives the object that would end it")
        XCTAssertEqual(timers.cancelled, [0])
    }

    func testARecordingClaimsOnlyAHeldInputThatStillRunsHigh() {
        XCTAssertFalse(hold.claim(airpods), "the first recording: nothing is held, an engine opens the input")
        park(airpods, seconds: 20)
        XCTAssertTrue(hold.claim(airpods), "held and at 44.1 kHz or more: read through its own IOProc")
        XCTAssertEqual(timers.cancelled, [0], "claimed in one step: the deadline cannot end the hold while the recording starts")
        timers.fire(0)
        XCTAssertEqual(hold.held, airpods)
        XCTAssertTrue(hold.claim(airpods), "held through the recording too: a rebuilt source reads it the same way")
        inputs.holdable = []
        XCTAssertFalse(hold.claim(airpods), "the headset fell back to its call mode: not claimed, and let go")
        XCTAssertNil(hold.held, "and it is let go, so that the engine opens it afresh")
        XCTAssertEqual(inputs.running, [])
    }

    func testAnInputThatGaveNothingToADirectReadIsNotHeldAgain() {
        park(airpods, seconds: 20)
        XCTAssertTrue(hold.claim(airpods))
        hold.gaveNothing(airpods)
        XCTAssertNil(hold.held, "the watchdog rebuilds on an engine: the hold is let go first")
        XCTAssertEqual(inputs.running, [])
        park(airpods, seconds: 20)
        XCTAssertNil(hold.held, "its stop does not hold it again")
        XCTAssertFalse(hold.claim(airpods), "so the next dictation opens an engine, not a silent direct read")
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops", "stop 73", "engine stops"])
        inputs.holdable.insert(usb)
        park(usb, seconds: 20)
        XCTAssertEqual(hold.held, usb, "another input is still held")
    }

    func testARefusedIOProcHoldsNothingAndTheNextStopTriesAgain() {
        inputs.refuse = true
        park(airpods, seconds: 20)
        XCTAssertNil(hold.held)
        XCTAssertTrue(timers.set.isEmpty)
        XCTAssertEqual(inputs.running, [], "an IOProc that could not have every stream off does not run")
        XCTAssertEqual(inputs.calls, ["start 73", "engine stops"], "the engine stops all the same")
        inputs.refuse = false
        park(airpods, seconds: 20)
        XCTAssertEqual(hold.held, airpods)
    }
}
