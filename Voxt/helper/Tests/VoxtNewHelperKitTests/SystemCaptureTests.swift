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

    func testSystemTapAudioFormatFollowsAggregateNominalSampleRate() throws {
        let tap48k = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let asbd48k = tap48k.streamDescription.pointee

        // Bluetooth HFP/SCO runs the output & aggregate device at 16 kHz even
        // when kAudioTapPropertyFormat reports 48 kHz (#6691).
        let resolvedHFP = try XCTUnwrap(systemTapAudioFormat(
            tapDescription: asbd48k,
            aggregateNominalRate: 16_000,
            outputNominalRate: 16_000
        ))
        XCTAssertEqual(resolvedHFP.sampleRate, 16_000)
        XCTAssertEqual(resolvedHFP.channelCount, 1)
        XCTAssertEqual(resolvedHFP.commonFormat, .pcmFormatFloat32)

        // Aggregate nominal rate takes precedence; output nominal rate is used
        // when aggregate query is unavailable; tap ASBD rate is the last fallback.
        XCTAssertEqual(
            systemTapSampleRate(tapFormatRate: 48_000, aggregateNominalRate: 24_000, outputNominalRate: 16_000),
            24_000
        )
        XCTAssertEqual(
            systemTapSampleRate(tapFormatRate: 48_000, aggregateNominalRate: nil, outputNominalRate: 16_000),
            16_000
        )
        XCTAssertEqual(
            systemTapSampleRate(tapFormatRate: 48_000, aggregateNominalRate: 0, outputNominalRate: 16_000),
            16_000
        )
        XCTAssertEqual(
            systemTapSampleRate(tapFormatRate: 48_000, aggregateNominalRate: nil, outputNominalRate: nil),
            48_000
        )
        var badASBD = asbd48k
        badASBD.mSampleRate = 0
        XCTAssertNil(systemTapAudioFormat(tapDescription: badASBD, aggregateNominalRate: nil, outputNominalRate: nil))

        // Regression for the 3:1 duration mismatch in #6691: 1.0 s of 16 kHz
        // audio (50 x 320 frames) must stay ~16000 samples (1.0 s) at 16 kHz,
        // not compress to ~5333 samples (1/3 s) as a 48 kHz resampler would.
        let resampler = try XCTUnwrap(MonoResampler(inputRate: resolvedHFP.sampleRate, rate: 16_000))
        var totalSamples = 0
        var chunk = (0 ..< 320).map { i in Float(sin(2.0 * .pi * 440.0 * Double(i) / 16_000.0)) * 0.25 }
        let listPtr = AudioBufferList.allocate(maximumBuffers: 1)
        defer { free(listPtr.unsafeMutablePointer) }
        try chunk.withUnsafeMutableBytes { raw in
            listPtr[0] = AudioBuffer(mNumberChannels: 1, mDataByteSize: UInt32(raw.count), mData: raw.baseAddress)
            for _ in 0 ..< 50 {
                let pcm = try XCTUnwrap(systemTapPCMBuffer(
                    from: UnsafePointer(listPtr.unsafeMutablePointer),
                    format: resolvedHFP,
                    subdeviceInputBuffers: 0
                ))
                let mono = try XCTUnwrap(MonoResampler.downmix(pcm, into: resampler.mono))
                if let out = resampler.convert(mono) {
                    totalSamples += Int(out.frameLength)
                }
            }
        }
        XCTAssertEqual(Double(totalSamples), 16_000, accuracy: 200)
    }

    func testSystemTapNeedsRestartDetectsSampleRateSwitch() {
        // Steady state (48 kHz A2DP or 16 kHz HFP) and sub-1 Hz jitter do not restart.
        XCTAssertFalse(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 48_000, outputNominalRate: 48_000))
        XCTAssertFalse(systemTapNeedsRestart(initialRate: 16_000, aggregateNominalRate: 16_000, outputNominalRate: 16_000))
        XCTAssertFalse(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 48_000.5, outputNominalRate: 48_000))
        XCTAssertFalse(systemTapNeedsRestart(initialRate: 16_000, aggregateNominalRate: nil, outputNominalRate: 16_000))
        XCTAssertFalse(systemTapNeedsRestart(initialRate: 16_000, aggregateNominalRate: 16_000, outputNominalRate: nil))

        // Dynamic A2DP <-> HFP transitions restart regardless of which device updates first.
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 48_000, outputNominalRate: 16_000))
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 16_000, outputNominalRate: 48_000))
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 16_000, outputNominalRate: 16_000))
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 16_000, aggregateNominalRate: 48_000, outputNominalRate: 48_000))

        // Unreadable or non-positive rates restart.
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: nil, outputNominalRate: nil))
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 0, outputNominalRate: 48_000))
        XCTAssertTrue(systemTapNeedsRestart(initialRate: 48_000, aggregateNominalRate: 48_000, outputNominalRate: .nan))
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
