import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard

@Suite struct HarnessCoreTests {
    private static func makePCM16Sine(freq: Double, amplitude: Double, sampleRate: Double = 16_000, durationSec: Double = 2.0) -> Data {
        let count = Int(sampleRate * durationSec)
        var data = Data(count: count * 2)
        data.withUnsafeMutableBytes { raw in
            let dst = raw.bindMemory(to: Int16.self)
            for i in 0..<count {
                let s = amplitude * sin(2.0 * Double.pi * freq * Double(i) / sampleRate)
                let clamped = max(-32768.0, min(32767.0, (s * 32767.0).rounded()))
                dst[i] = Int16(clamped).littleEndian
            }
        }
        return data
    }

    private static func rms(_ data: Data, skipInitialSamples: Int = 0) -> Double {
        let total = data.count / 2
        guard total > skipInitialSamples else { return 0 }
        var sq = 0.0
        data.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Int16.self)
            for i in skipInitialSamples..<total {
                let v = Double(Int16(littleEndian: src[i])) / 32768.0
                sq += v * v
            }
        }
        return sqrt(sq / Double(total - skipInitialSamples))
    }

    private static func maxAbs(_ data: Data) -> Double {
        let total = data.count / 2
        var pk = 0.0
        data.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Int16.self)
            for i in 0..<total {
                let a = abs(Double(Int16(littleEndian: src[i])) / 32768.0)
                if a > pk { pk = a }
            }
        }
        return pk
    }

    @Test func butterworth4thOrder140HzCutsRumbleAndPreservesSpeech() {
        // 60 Hz rumble must be attenuated > 24 dB (ratio < 0.063) by 4th-order 140 Hz Butterworth HPF.
        let rumble60 = Self.makePCM16Sine(freq: 60, amplitude: 0.5)
        let filtered60 = PCM16ButterworthHPF.filter(rumble60, sampleRate: 16_000, cutoffHz: 140)
        let ratio60 = Self.rms(filtered60, skipInitialSamples: 1600) / Self.rms(rumble60, skipInitialSamples: 1600)
        #expect(ratio60 < 0.063, "Expected 60 Hz ratio < 0.063 (>24 dB cut), got \(ratio60)")

        // 1 kHz & 2.5 kHz speech tones must stay virtually untouched.
        let speech1k = Self.makePCM16Sine(freq: 1000, amplitude: 0.3)
        let ratio1k = Self.rms(PCM16ButterworthHPF.filter(speech1k, sampleRate: 16_000, cutoffHz: 140), skipInitialSamples: 1600) / Self.rms(speech1k, skipInitialSamples: 1600)
        #expect(ratio1k >= 0.95, "Expected 1 kHz speech ratio >= 0.95, got \(ratio1k)")

        let speech2500 = Self.makePCM16Sine(freq: 2500, amplitude: 0.3)
        let ratio2500 = Self.rms(PCM16ButterworthHPF.filter(speech2500, sampleRate: 16_000, cutoffHz: 140), skipInitialSamples: 1600) / Self.rms(speech2500, skipInitialSamples: 1600)
        #expect(ratio2500 >= 0.98, "Expected 2.5 kHz speech ratio >= 0.98, got \(ratio2500)")

        // Chunked streaming must be bit-identical to single-pass filtering.
        let singlePass = PCM16ButterworthHPF.filter(speech1k, sampleRate: 16_000, cutoffHz: 140)
        var streaming = PCM16ButterworthHPF(sampleRate: 16_000, cutoffHz: 140)
        var chunked = Data()
        let chunkBytes = 3200 // 100 ms chunks
        var offset = 0
        while offset < speech1k.count {
            let end = min(offset + chunkBytes, speech1k.count)
            chunked.append(streaming.process(speech1k.subdata(in: offset..<end)))
            offset = end
        }
        #expect(chunked == singlePass)

        // Reset restores initial state identically.
        streaming.reset()
        #expect(streaming.process(speech1k) == singlePass)

        // Empty input never crashes.
        #expect(PCM16ButterworthHPF.filter(Data()).isEmpty)
    }

    @Test func streamingSoftAGCLiftsQuietSpeechDoesNotPumpSilenceAndLimitsLoudPeaks() {
        // 1. Quiet speech (-42 dBFS RMS bursts over -55 dBFS floor) -> lifted smoothly with gainDB > 10.0 and zero clipping.
        var agcQuiet = StreamingSoftAGC(sampleRate: 16_000)
        let noiseChunk = Self.makePCM16Sine(freq: 300, amplitude: pow(10.0, -55.0 / 20.0) * sqrt(2.0), durationSec: 0.1)
        let speechChunk = Self.makePCM16Sine(freq: 500, amplitude: pow(10.0, -42.0 / 20.0) * sqrt(2.0), durationSec: 0.1)
        var quietOut = Data()
        for i in 0..<25 {
            // Alternating realistic speech pauses (400 ms) and utterances (600 ms).
            let src = (i % 10 < 4) ? noiseChunk : speechChunk
            quietOut.append(agcQuiet.process(src))
        }
        #expect(agcQuiet.meanAppliedGainDB > 10.0, "Expected quiet speech boost > 10 dB, got \(agcQuiet.meanAppliedGainDB)")
        #expect(Self.maxAbs(quietOut) <= 0.75, "Expected peak <= 0.75 (-2.5 dBFS headroom), got \(Self.maxAbs(quietOut))")

        // 2. Pure quiet noise (-55 dBFS, no speech) -> NEVER pumped upward.
        var agcSilence = StreamingSoftAGC(sampleRate: 16_000)
        for _ in 0..<20 {
            _ = agcSilence.process(noiseChunk)
        }
        #expect(agcSilence.lastAppliedGainDB <= 1.0, "Silence floor must not be pumped, got \(agcSilence.lastAppliedGainDB)")
        #expect(agcSilence.meanAppliedGainDB <= 1.0, "Mean gain on silence must be <= 1.0, got \(agcSilence.meanAppliedGainDB)")

        // 3. Loud close-mic speech (-8 dBFS RMS bursts over -55 dBFS pauses) -> attenuated & peak-limited below -3 dBFS.
        var agcLoud = StreamingSoftAGC(sampleRate: 16_000)
        let loudChunk = Self.makePCM16Sine(freq: 500, amplitude: pow(10.0, -8.0 / 20.0) * sqrt(2.0), durationSec: 0.1)
        var loudTail = Data()
        for i in 0..<25 {
            let src = (i % 10 < 4) ? noiseChunk : loudChunk
            let processed = agcLoud.process(src)
            if i >= 10 {
                loudTail.append(processed)
            }
        }
        #expect(agcLoud.lastAppliedGainDB < 0.0, "Loud speech should be attenuated, got \(agcLoud.lastAppliedGainDB)")
        #expect(Self.maxAbs(loudTail) <= 0.72, "Loud peaks must be limited near -3 dBFS, got \(Self.maxAbs(loudTail))")

        // 4. Immediate continuous quiet speech with NO prior pause (5 chunks @ -42 dBFS) -> fast boost > 10 dB.
        var agcImmediate = StreamingSoftAGC(sampleRate: 16_000)
        for _ in 0..<5 {
            _ = agcImmediate.process(speechChunk)
        }
        #expect(agcImmediate.lastAppliedGainDB > 10.0, "Immediate quiet speech with no prior pause must be boosted > 10 dB, got \(agcImmediate.lastAppliedGainDB)")
    }

    @Test func finishOutcomeExposesAppliedGainDBWithZeroDefault() {
        let def = KeyboardRealtimeStreamer.FinishOutcome(text: "ok", wsConnectMs: 120, completedTurns: 1, fallbackReason: nil)
        #expect(def.appliedGainDB == 0.0)

        let withGain = KeyboardRealtimeStreamer.FinishOutcome(text: "ok", wsConnectMs: 120, completedTurns: 1, fallbackReason: nil, appliedGainDB: 14.5)
        #expect(withGain.appliedGainDB == 14.5)
    }

    @Test func webKitAudioCaptureZeroMicWarmContractAndSafetyGuards() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let iosRoot = testFile
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
        let webkitURL = iosRoot.appendingPathComponent("App/Keyboard/ExperimentalWebKit/WebKitAudioCapture.swift")
        let source = try String(contentsOf: webkitURL, encoding: .utf8)

        // Zero-mic AudioContext pre-warm + per-stage startup timing telemetry + external headset guard.
        #expect(source.contains("window.__voxtWarmContext"), "WebKitAudioCapture must pre-warm AudioContext without touching the mic")
        #expect(source.contains("ctxMs") && source.contains("preEnumMs") && source.contains("gumMs") && source.contains("postEnumMs") && source.contains("connectMs"), "WebKitAudioCapture must record per-stage startup timing")
        #expect(source.contains("hasExternalAudioInput"), "WebKitAudioCapture must preserve pre-start external headset routing when an external mic exists")
        #expect(!source.contains("listAudioInputs().then("), "WebKitAudioCapture must NEVER swap Bluetooth mics asynchronously mid-recording after started")

        // Permanent guardrail: NEVER open the microphone automatically on keyboard appear.
        #expect(!source.contains("window.__voxtPrearm"), "WebKitAudioCapture must NEVER auto-open the microphone before explicit user tap")
        #expect(!source.contains("preRoll"), "WebKitAudioCapture must NOT silently buffer mic audio before explicit user tap")

        // All historical safety invariants preserved.
        #expect(source.contains("websiteDataStore = .nonPersistent()"))
        #expect(!source.contains("hostView.addSubview("))
        #expect(!source.contains("echoCancellation: true"))
        #expect(source.contains("echoCancellation: false"))
        #expect(source.contains("ctx.state === 'running'") && source.contains("interrupted"))
        #expect(source.contains("audioFrameWatchdog") && source.contains("func closeAudioContext()"))
    }
}
