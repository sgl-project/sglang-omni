@testable import VoxtNewHelperKit
import Foundation
import XCTest

private final class FakeBluetoothHardware: BluetoothWarmHoldHardware, @unchecked Sendable {
    var stereoDevices: [UInt32: StereoHFPDevice] = [:]
    var alive: Set<UInt32> = []
    var setFormatResult = true
    var startHoldResult = true

    var events: [String] = []
    var deviceGoneCallbacks: [UInt32: @Sendable () -> Void] = [:]

    func stereoHFPDevice(for inputID: UInt32) -> StereoHFPDevice? {
        stereoDevices[inputID]
    }

    func isAlive(_ deviceID: UInt32) -> Bool {
        alive.contains(deviceID)
    }

    func setBluetoothFormat(_ format: Int, on outputID: UInt32) -> Bool {
        events.append("btfo(\(outputID),\(format))")
        return setFormatResult
    }

    func startZeroStreamHold(on inputID: UInt32, onDeviceGone: @escaping @Sendable () -> Void) -> Bool {
        events.append("holdStart(\(inputID))")
        guard startHoldResult else { return false }
        deviceGoneCallbacks[inputID] = onDeviceGone
        return true
    }

    func stopZeroStreamHold(on inputID: UInt32) {
        events.append("holdStop(\(inputID))")
        deviceGoneCallbacks.removeValue(forKey: inputID)
    }

    func setSleepingIsAllowed(_ allowed: Bool) {
        events.append("sleep(\(allowed ? 1 : 0))")
    }
}

private final class FakeLingerClock: @unchecked Sendable {
    var scheduledDelays: [TimeInterval] = []
    private var pending: [(id: Int, cancelled: Bool, action: @Sendable () -> Void)] = []
    private var nextID = 0

    func schedule(_ delay: TimeInterval, _ action: @escaping @Sendable () -> Void) -> (@Sendable () -> Void) {
        nextID += 1
        let id = nextID
        scheduledDelays.append(delay)
        pending.append((id, false, action))
        return { [weak self] in
            guard let self else { return }
            if let idx = self.pending.firstIndex(where: { $0.id == id }) {
                self.pending[idx].cancelled = true
            }
        }
    }

    func fireLast() {
        guard let last = pending.last, !last.cancelled else { return }
        last.action()
    }
}

final class BluetoothWarmHoldTests: XCTestCase {
    private let pods = StereoHFPDevice(inputID: 123, outputID: 102, uid: "40-B3-FA-73-DB-5F:input")

    func testPairedBluetoothOutputUID() {
        XCTAssertEqual(pairedBluetoothOutputUID(for: "40-B3-FA-73-DB-5F:input"), "40-B3-FA-73-DB-5F:output")
        XCTAssertNil(pairedBluetoothOutputUID(for: "BuiltInMicrophoneDevice"))
        XCTAssertNil(pairedBluetoothOutputUID(for: "40-B3-FA-73-DB-5F:output"))
    }

    func testNonStereoHFPDeviceSkipsHoldAndReleasesPrevious() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        let clock = FakeLingerClock()
        let hold = BluetoothWarmHold(hardware: hw, lingerSeconds: 20, scheduleLinger: clock.schedule)

        XCTAssertEqual(hold.beginRecording(inputID: 123), pods)
        hold.endRecording(park: true)
        XCTAssertTrue(hold.isHolding)
        hw.events.removeAll()

        // Switching to a built-in or legacy HFP mic tears down the AirPods hold.
        XCTAssertNil(hold.beginRecording(inputID: 95))
        XCTAssertFalse(hold.isHolding)
        XCTAssertNil(hold.currentDevice)
        XCTAssertEqual(hw.events, ["holdStop(123)", "btfo(102,0)"])
    }

    func testStereoHFPLifeCycleLingersAndReusesWithoutTogglingBTFO() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        let clock = FakeLingerClock()
        let hold = BluetoothWarmHold(hardware: hw, lingerSeconds: 20, scheduleLinger: clock.schedule)

        // First recording (cold): enables btfo=1 and disallows idle sleep.
        XCTAssertEqual(hold.beginRecording(inputID: 123), pods)
        XCTAssertFalse(hold.isHolding)
        XCTAssertEqual(hw.events, ["btfo(102,1)", "sleep(0)"])

        // Stop with park: starts zero-stream hold, allows idle sleep, arms 20 s linger.
        hw.events.removeAll()
        hold.endRecording(park: true)
        XCTAssertTrue(hold.isHolding)
        XCTAssertEqual(clock.scheduledDelays, [20])
        XCTAssertEqual(hw.events, ["holdStart(123)", "sleep(1)"])

        // Second recording within linger: cancels timer, keeps warm hold & btfo=1.
        hw.events.removeAll()
        XCTAssertEqual(hold.beginRecording(inputID: 123), pods)
        XCTAssertTrue(hold.isHolding)
        XCTAssertEqual(hw.events, ["sleep(0)"])

        // Second stop re-arms linger without restarting the zero-stream hold.
        hw.events.removeAll()
        hold.endRecording(park: true)
        XCTAssertEqual(hw.events, ["sleep(1)"])

        // Linger expiry tears down hold and restores btfo=0.
        hw.events.removeAll()
        clock.fireLast()
        XCTAssertFalse(hold.isHolding)
        XCTAssertNil(hold.currentDevice)
        XCTAssertEqual(hw.events, ["holdStop(123)", "btfo(102,0)"])
    }

    func testErrorStopDoesNotLinger() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        let clock = FakeLingerClock()
        let hold = BluetoothWarmHold(hardware: hw, lingerSeconds: 20, scheduleLinger: clock.schedule)

        _ = hold.beginRecording(inputID: 123)
        hw.events.removeAll()
        hold.endRecording(park: false)

        XCTAssertFalse(hold.isHolding)
        XCTAssertTrue(clock.scheduledDelays.isEmpty)
        XCTAssertEqual(hw.events, ["btfo(102,0)", "sleep(1)"])
    }

    func testFailedHoldStartReleasesBTFOImmediately() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        hw.startHoldResult = false
        let clock = FakeLingerClock()
        let hold = BluetoothWarmHold(hardware: hw, lingerSeconds: 20, scheduleLinger: clock.schedule)

        _ = hold.beginRecording(inputID: 123)
        hw.events.removeAll()
        hold.endRecording(park: true)

        XCTAssertFalse(hold.isHolding)
        XCTAssertNil(hold.currentDevice)
        XCTAssertEqual(hw.events, ["holdStart(123)", "btfo(102,0)", "sleep(1)"])
    }

    func testDeviceDisconnectDuringLingerReleasesCleanly() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        let clock = FakeLingerClock()
        let hold = BluetoothWarmHold(hardware: hw, lingerSeconds: 20, scheduleLinger: clock.schedule)

        _ = hold.beginRecording(inputID: 123)
        hold.endRecording(park: true)
        hw.alive.removeAll()
        hw.events.removeAll()

        hw.deviceGoneCallbacks[123]?()
        XCTAssertFalse(hold.isHolding)
        XCTAssertNil(hold.currentDevice)
        // Output device is no longer alive, so btfo(0) is skipped cleanly.
        XCTAssertEqual(hw.events, ["holdStop(123)"])
    }

    func testReleaseAllCleansUpOnSleepOrShutdown() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        let clock = FakeLingerClock()
        let hold = BluetoothWarmHold(hardware: hw, lingerSeconds: 20, scheduleLinger: clock.schedule)

        _ = hold.beginRecording(inputID: 123)
        hold.endRecording(park: true)
        hw.events.removeAll()

        hold.releaseAll()
        XCTAssertFalse(hold.isHolding)
        XCTAssertNil(hold.currentDevice)
        XCTAssertEqual(hw.events, ["holdStop(123)", "btfo(102,0)"])
    }

    func testBTFORefusalFallsBackToNil() {
        let hw = FakeBluetoothHardware()
        hw.stereoDevices[123] = pods
        hw.alive = [123, 102]
        hw.setFormatResult = false
        let hold = BluetoothWarmHold(hardware: hw)

        XCTAssertNil(hold.beginRecording(inputID: 123))
        XCTAssertNil(hold.currentDevice)
        XCTAssertEqual(hw.events, ["btfo(102,1)"])
    }
}
