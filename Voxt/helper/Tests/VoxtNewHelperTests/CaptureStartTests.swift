import Foundation
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

final class CaptureStartTests: XCTestCase {
    func testSplitBluetoothInputStartsDirectly() {
        var attempts = 0
        func direct(_ input: String? = "mic:input", output: String? = "speaker:output",
                    defaultInput: UInt32 = 1, outputID: UInt32 = 2, rate: Double = 16000,
                    bluetooth: Set<UInt32> = [1, 2], restarting: Bool = false, starts: Bool = true) -> Bool {
            trySplitBluetoothInput(1, chosenUID: input, defaultInput: defaultInput, restarting: restarting,
                                   isBluetooth: bluetooth.contains, sampleRate: { _ in rate },
                                   output: { output.map { (outputID, $0) } }) {
                attempts += 1
                return starts
            }
        }
        XCTAssertTrue(direct())
        XCTAssertFalse(direct(starts: false), "An IOProc that cannot start must allow engine fallback")
        XCTAssertFalse(direct(restarting: true), "A silent direct read must allow engine recovery")
        XCTAssertEqual(attempts, 2)
        XCTAssertFalse(direct(defaultInput: 3))
        XCTAssertFalse(direct(outputID: 1))
        XCTAssertFalse(direct(output: nil))
        XCTAssertFalse(direct(":input"))
        XCTAssertTrue(direct(rate: 8000))
        XCTAssertFalse(direct("unknown"))
        XCTAssertFalse(direct(output: ":output"))
        XCTAssertFalse(direct(rate: 7999))
        XCTAssertFalse(direct(rate: .nan))
        XCTAssertFalse(direct(nil), "Keep following the system default")
        XCTAssertFalse(direct(output: "mic:output"), "One headset can expose two device IDs")
        XCTAssertFalse(direct(output: "unknown"))
        XCTAssertFalse(direct(rate: 0))
        XCTAssertFalse(direct(rate: 44100))
        XCTAssertFalse(direct(bluetooth: [1]))
        XCTAssertFalse(direct(bluetooth: [2]))
        XCTAssertEqual(attempts, 3)
    }

    func testActiveRecordingFallsBackInOrder() throws {
        let run = CaptureRun(out: Writer(handle: .nullDevice), job: "fallback",
                             params: CaptureParams(devices: ["", "AirPods", "USB"]), system: false,
                             file: nil, t0: 0, onEnd: { _ in })
        defer { _ = run.cancel() }
        var attempts: [String?] = []
        try run.beginMicrophone { uid in
            attempts.append(uid)
            if uid != nil { throw RPCError(Code.deviceUnavailable, "unavailable") }
        }
        XCTAssertEqual(attempts, ["AirPods", "USB", nil])
    }

    func testStopAndCancelDuringPreferredInputStartNeverOpenAnotherInput() {
        for cancel in [false, true] {
            for failed in [false, true] {
                let entered = DispatchSemaphore(value: 0)
                let resume = DispatchSemaphore(value: 0)
                let began = DispatchSemaphore(value: 0)
                let duplicate = DispatchSemaphore(value: 0)
                let stopped = DispatchSemaphore(value: 0)
                let released = DispatchSemaphore(value: 0)
                let run = CaptureRun(out: Writer(handle: .nullDevice), job: "stop-during-start",
                                     params: CaptureParams(devices: ["AirPods", "USB"]), system: false,
                                     file: nil, t0: 0, onEnd: { _ in released.signal() })
                DispatchQueue.global().async {
                    defer { began.signal() }
                    do {
                        try run.beginMicrophone { uid in
                            guard uid == "AirPods" else { return XCTFail("opened another input after stop: \(uid ?? "default")") }
                            entered.signal()
                            guard resume.wait(timeout: .now() + 5) == .success else { return XCTFail("start was never resumed") }
                            if failed { throw RPCError(Code.deviceUnavailable, "IOProc refused") }
                        }
                    } catch {
                        XCTFail("the stop owns the job's answer: \(error)")
                    }
                }
                XCTAssertEqual(entered.wait(timeout: .now() + 5), .success)
                // The second request is rejected once the first has marked the job ended.
                for _ in 0..<2 {
                    DispatchQueue.global().async {
                        let accepted = cancel ? run.cancel() : run.finish(reason: CaptureReason.stopped)
                        (accepted ? stopped : duplicate).signal()
                    }
                }
                XCTAssertEqual(duplicate.wait(timeout: .now() + 5), .success)
                XCTAssertEqual(released.wait(timeout: .now()), .timedOut, "the next job must wait for this start to unwind")
                resume.signal()
                XCTAssertEqual(began.wait(timeout: .now() + 5), .success)
                XCTAssertEqual(stopped.wait(timeout: .now() + 5), .success)
                XCTAssertEqual(released.wait(timeout: .now()), .success)
            }
        }
    }
}
