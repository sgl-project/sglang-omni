@preconcurrency import AVFoundation
import CoreAudio
@testable import VoxtNewHelperKit
import XCTest

/// capture.system's pure parts: the tap it asks Core Audio for, the slots
/// that let it run beside one capture.start, and its test-only file input.
final class SystemCaptureTests: XCTestCase {
    final class Run {}

    func testTapPlanLeavesOutOwnProcesses() {
        let p = systemTapPlan(ownPIDs: [812, 0, 1, 811, 812])
        XCTAssertEqual(p.pids, [812, 811])
        XCTAssertTrue(p.mono && p.mixdown && p.isPrivate && p.exclusive)
        XCTAssertFalse(p.muted, "the user must still hear the call")
    }

    func testTapNamesNoOutputOnMacOS15() {
        XCTAssertFalse(systemTapNamesOutput(macOS: 15), "a mono tap on one output does not record there (#4939)")
        XCTAssertTrue(systemTapNamesOutput(macOS: 26))
    }

    func testTapInputBufferIndexSkipsSubdeviceInputBuffers() {
        func select(_ channels: [UInt32], subdevice: Int?, expected: UInt32 = 1) -> Int? {
            selectSystemTapBufferIndex(
                count: channels.count,
                subdeviceInputBuffers: subdevice,
                expectedChannels: expected,
                channelsAt: { channels[$0] }
            )
        }
        // Output-only device (e.g. MacBook speakers): only the tap's mono buffer.
        XCTAssertEqual(select([1], subdevice: 0), 0)
        // Duplex virtual output (e.g. BoomAudio 6-ch input + mono tap, #5336): skip buffer 0.
        XCTAssertEqual(select([6, 1], subdevice: 1), 1)
        // Multiple subdevice input streams ahead of the tap.
        XCTAssertEqual(select([2, 2, 1], subdevice: 2), 2)
        // Subdevice with a 1-channel input stream as well: subdeviceInputBuffers disambiguates.
        XCTAssertEqual(select([1, 1], subdevice: 1), 1)
        // Failed CoreAudio query (nil): accept 1-buffer output-only devices, reject ambiguous multi-buffer lists.
        XCTAssertEqual(select([1], subdevice: nil), 0)
        XCTAssertNil(select([2, 1], subdevice: nil))
        XCTAssertNil(select([1, 1], subdevice: nil))
        XCTAssertNil(select([6], subdevice: nil))
        // Missing tap (count <= subdeviceInputBuffers) never selects a subdevice mic buffer.
        XCTAssertNil(select([2, 1], subdevice: 2))
        XCTAssertNil(select([1], subdevice: 1))
        XCTAssertNil(select([6, 1], subdevice: 99))
        XCTAssertNil(select([1, 6], subdevice: 0))
        // Empty or channel-mismatched list returns nil.
        XCTAssertNil(select([], subdevice: 0))
        XCTAssertNil(select([6], subdevice: 1))
    }

    func testTapPCMBufferReadsTrailingTapBufferPastSilentSubdeviceInput() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let expectedTap: [Float] = [0.25, -0.5, 0.75, -0.125]
        var silentSubdevice = [Float](repeating: 0, count: 6 * 4)
        var tapSignal = expectedTap
        let listPtr = AudioBufferList.allocate(maximumBuffers: 2)
        defer { free(listPtr.unsafeMutablePointer) }
        try silentSubdevice.withUnsafeMutableBytes { silentRaw in
            try tapSignal.withUnsafeMutableBytes { tapRaw in
                listPtr[0] = AudioBuffer(
                    mNumberChannels: 6,
                    mDataByteSize: UInt32(silentRaw.count),
                    mData: silentRaw.baseAddress
                )
                listPtr[1] = AudioBuffer(
                    mNumberChannels: 1,
                    mDataByteSize: UInt32(tapRaw.count),
                    mData: tapRaw.baseAddress
                )
                let pcm = try XCTUnwrap(systemTapPCMBuffer(
                    from: UnsafePointer(listPtr.unsafeMutablePointer),
                    format: format,
                    subdeviceInputBuffers: 1
                ))
                XCTAssertEqual(pcm.frameLength, 4)
                let channel = try XCTUnwrap(pcm.floatChannelData?[0])
                let samples = Array(UnsafeBufferPointer(start: channel, count: Int(pcm.frameLength)))
                XCTAssertEqual(samples, expectedTap)
                // Missing tap (count <= subdeviceInputBuffers) or unknown query (nil) rejects multi-buffer lists.
                XCTAssertNil(systemTapPCMBuffer(
                    from: UnsafePointer(listPtr.unsafeMutablePointer),
                    format: format,
                    subdeviceInputBuffers: 2
                ))
                XCTAssertNil(systemTapPCMBuffer(
                    from: UnsafePointer(listPtr.unsafeMutablePointer),
                    format: format,
                    subdeviceInputBuffers: nil
                ))
            }
        }
    }

    func testCaptureUsesAggregateNominalRate() throws {
        let tap = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        for rate in [16_000.0, 24_000.0, 44_100.0, 48_000.0] {
            let format = systemTapFormat(tap, aggregateSampleRate: rate)
            XCTAssertEqual(format.sampleRate, rate)
            // The tap advertises 48 kHz, but the aggregate delivers its own
            // nominal rate. Labelling those buffers 48 kHz captured one third
            // of a 16 kHz HFP stream. Allow the converter's latency and one frame.
            let seconds = try captureSeconds([(rate, 1.0)], tap: tap)
            XCTAssertEqual(seconds, 1.0, accuracy: 0.1,
                           "a 1 s aggregate stream at \(rate) Hz captured \(seconds) s")
        }
    }

    func testCaptureKeepsFramingAcrossAggregateRateChanges() throws {
        let tap = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let rates = [48_000.0, 16_000.0, 44_100.0, 24_000.0, 48_000.0]
        // A restart builds a new resampler at the new rate but keeps the same
        // output framer. Four switches must not shorten or split the recording.
        let seconds = try captureSeconds(rates.map { ($0, 0.4) }, tap: tap)
        XCTAssertEqual(seconds, 2.0, accuracy: 0.2)
    }

    func testCaptureFallsBackToTapRateWhenAggregateRateIsUnavailable() throws {
        let tap = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        for rate in [nil, 0.0, -16_000.0, Double.nan] {
            XCTAssertEqual(systemTapFormat(tap, aggregateSampleRate: rate).sampleRate, 48_000)
        }
    }

    private func captureSeconds(_ segments: [(rate: Double, seconds: Double)], tap: AVAudioFormat) throws -> Double {
        let captureRate = 16_000
        var framer = PCMFramer(sampleRate: captureRate, frameMs: 100, levelHz: 20)
        for segment in segments {
            let format = systemTapFormat(tap, aggregateSampleRate: segment.rate)
            let input = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: format.sampleRate, channels: 1))
            let res = try XCTUnwrap(MonoResampler(inputRate: format.sampleRate, rate: captureRate))
            let chunk = AVAudioFrameCount(format.sampleRate / 10)
            for _ in 0 ..< Int(segment.seconds * 10) {
                let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: input, frameCapacity: chunk))
                buffer.frameLength = chunk
                let mono = try XCTUnwrap(MonoResampler.downmix(buffer, into: res.mono))
                guard let converted = res.convert(mono) else { continue }
                let samples = UnsafeBufferPointer(start: converted.floatChannelData![0], count: Int(converted.frameLength))
                _ = framer.push(samples)
            }
        }
        if let last = framer.flush() { _ = last }
        return Double(framer.samplesSeen) / Double(captureRate)
    }

    func testSelfTestTapsTheHelperAloneAndMuted() {
        let p = systemAudioTestPlan(helperPID: 812)
        XCTAssertEqual(p.pids, [812])
        XCTAssertFalse(p.exclusive, "no other app's sound")
        XCTAssertTrue(p.muted, "the tone must not reach the speakers")
        XCTAssertTrue(p.mono && p.mixdown && p.isPrivate)
    }

    func testSelfTestHearsItsToneAndNotSilence() {
        // The tone comes back at 0.7 times its level over Bluetooth.
        let tone: [Float] = [0, 0.7 * systemAudioTestTone, -0.7 * systemAudioTestTone]
        XCTAssertTrue(tone.withUnsafeBufferPointer(systemAudioTestHeard))
        XCTAssertFalse([Float](repeating: 0, count: 512).withUnsafeBufferPointer(systemAudioTestHeard))
    }

    func testOneOfEachKind() throws {
        var slots = CaptureSlots<Run>()
        let mic = Run(), sys = Run()
        try slots.claim(Method.captureStart, job: "m", mic)
        try slots.claim(Method.captureSystem, job: "s", sys)
        XCTAssertThrowsError(try slots.claim(Method.captureSystem, job: "s2", Run())) { e in
            XCTAssertEqual((e as? RPCError)?.code, Code.busy)
            XCTAssertEqual((e as? RPCError)?.message, "A recording is running already (s)")
        }
        XCTAssertThrowsError(try slots.claim(Method.captureStart, job: "m2", Run()))
        XCTAssertTrue(slots.run(job: "s") === sys)
        XCTAssertTrue(slots.run(job: "m") === mic)
        XCTAssertNil(slots.run(job: "x"))
        XCTAssertEqual(slots.all.count, 2)

        slots.release(sys)
        XCTAssertNil(slots.run(job: "s"))
        slots.release(sys)
        XCTAssertTrue(slots.run(job: "m") === mic)
        try slots.claim(Method.captureSystem, job: "s3", Run())
    }

    func testSystemFileFromEnvironment() {
        XCTAssertNil(CaptureFileConfig.system(from: [:]))
        XCTAssertNil(CaptureFileConfig.system(from: ["VOXTNEW_HELPER_CAPTURE_FILE": "/tmp/mic.wav"]))
        XCTAssertNil(CaptureFileConfig.system(from: ["VOXTNEW_HELPER_SYSTEM_FILE": ""]))
        let c = CaptureFileConfig.system(from: ["VOXTNEW_HELPER_SYSTEM_FILE": "/tmp/call.wav",
                                                "VOXTNEW_HELPER_CAPTURE_FILE": "/tmp/mic.wav",
                                                "VOXTNEW_HELPER_CAPTURE_SPEED": "4"])
        XCTAssertEqual(c, CaptureFileConfig(path: "/tmp/call.wav", speed: 4))
    }

    func testSystemParamsCarryOver() {
        let c = SystemParams(sampleRate: 16000, frameMs: 100, levelHz: 20, maxSeconds: 7200).capture
        XCTAssertNil(c.devices)
        XCTAssertEqual(c.frameMs, 100)
        XCTAssertEqual(c.levelHz, 20)
        XCTAssertEqual(c.maxSeconds, 7200)
    }

    func testIdleOutputKeepsItsPlaceBeforeFirstBuffer() {
        var clock = SystemCaptureClock(sampleRate: 16000, startedAt: 1000)
        XCTAssertEqual(clock.silenceWhileIdle(at: 1150, written: 0), 0)
        XCTAssertEqual(clock.silenceWhileIdle(at: 3100, written: 0), 30400)
        // A 20 ms buffer arrives 2.2 seconds into the recording. Account
        // for both its duration and the silence already emitted.
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 3200, samples: 320, written: 30400), 4480)
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 3220, samples: 320, written: 35200), 0)
        XCTAssertEqual(clock.silenceWhileIdle(at: 3350, written: 35520), 0)
        XCTAssertEqual(clock.silenceWhileIdle(at: 3720, written: 35520), 4800)
    }

    func testShortGapIsNotPaddedLater() {
        var clock = SystemCaptureClock(sampleRate: 16000, startedAt: 0)
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 100, samples: 1600, written: 0), 0)
        // 150 ms later: under the grace, left alone (the archive places it by its time stamp).
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 250, samples: 1600, written: 1600), 0)
        // After a 300 ms gap only that gap is padded (less the buffer), not
        // the 50 ms left alone before it as well.
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 550, samples: 1600, written: 3200), 3200)
        XCTAssertEqual(clock.silenceWhileIdle(at: 1050, written: 8000), 4800)
    }

    func testCappedPaddingIsNotPaddedLater() {
        var clock = SystemCaptureClock(sampleRate: 16000, startedAt: 0)
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 100, samples: 1600, written: 0), 0)
        // 400 ms after the last buffer, a 100 ms buffer: 300 ms missing, but
        // its time stamp leaves room for 100 ms (the output's latency fell,
        // AirPods to the speakers).
        XCTAssertEqual(clock.silenceBeforeBuffer(at: 500, samples: 1600, written: 1600, limit: 1600), 1600)
        // Idle after it: only what the idle time adds, not the 200 ms held back.
        XCTAssertEqual(clock.silenceWhileIdle(at: 1000, written: 4800), 4800)
    }

    func testIdleOutputFillsToStopWithoutOverwritingAudio() {
        let clock = SystemCaptureClock(sampleRate: 16000, startedAt: 500)
        XCTAssertEqual(clock.silenceWhileIdle(at: 1500, written: 9600, stopping: true), 6400)
        XCTAssertEqual(clock.silenceWhileIdle(at: 1500, written: 16200, stopping: true), 0)
    }
}
