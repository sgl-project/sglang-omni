import Foundation
import Testing
@testable import VoxtKit

@Suite("Audio Front-End & Mic Selection")
struct AudioFrontEndTests {
    @Test func preferredBuiltInMicPrefersBottomCardioidOverFrontAndSubcardioid() {
        let candidates = [
            MicRecorder.BuiltInMicCandidate(id: 0, orientation: .back, supportedPatterns: [.cardioid]),
            MicRecorder.BuiltInMicCandidate(id: 1, orientation: .front, supportedPatterns: [.cardioid, .subcardioid]),
            MicRecorder.BuiltInMicCandidate(id: 2, orientation: .bottom, supportedPatterns: [.omnidirectional, .subcardioid, .cardioid]),
        ]
        let choice = MicRecorder.preferredBuiltInMicChoice(from: candidates)
        #expect(choice == MicRecorder.BuiltInMicChoice(id: 2, pattern: .cardioid))
    }

    @Test func preferredBuiltInMicFallsBackToFrontSubcardioidOrNilWhenOmnidirectionalOnly() {
        let frontOnly = [
            MicRecorder.BuiltInMicCandidate(id: 0, orientation: .bottom, supportedPatterns: [.omnidirectional]),
            MicRecorder.BuiltInMicCandidate(id: 1, orientation: .front, supportedPatterns: [.subcardioid, .omnidirectional]),
        ]
        #expect(MicRecorder.preferredBuiltInMicChoice(from: frontOnly) == MicRecorder.BuiltInMicChoice(id: 1, pattern: .subcardioid))

        let omniOnly = [
            MicRecorder.BuiltInMicCandidate(id: 0, orientation: .bottom, supportedPatterns: [.omnidirectional]),
        ]
        #expect(MicRecorder.preferredBuiltInMicChoice(from: omniOnly) == nil)
    }

    @Test func realGoCoreAudioCleanBoostsQuietWhisperAndStripsLowRumble() async throws {
        let rate = Recording.sampleRate
        let total = rate * 5 / 2 // 2.5 s: 1.0 s quiet rumble + 1.5 s -34 dBFS tone
        let toneAmp = Float(pow(10.0, -34.0 / 20.0) * sqrt(2.0))
        let rumbleAmp = Float(pow(10.0, -24.0 / 20.0) * sqrt(2.0))
        let samples: [Float] = (0..<total).map { i in
            let t = Double(i) / Double(rate)
            var v = rumbleAmp * Float(sin(2.0 * .pi * 45.0 * t))
            if i >= rate {
                v += toneAmp * Float(sin(2.0 * .pi * 440.0 * t))
            }
            return v
        }
        let pcm = WAV.encodePCM16(samples[...])
        let core = VoxtCore()
        let res = try await core.cleanAudio(AudioCleanRequest(pcmBase64: pcm.base64EncodedString(), sampleRate: rate))
        let decoded = WAV.decodePCM16(try #require(Data(base64Encoded: res.pcmBase64)))

        #expect(decoded.count == samples.count)
        #expect(res.report.gainDB >= 10.0)

        // Lead 0.2..0.9 s rumble should be strongly attenuated by 95 Hz 4th-order HPF.
        let leadIn = rmsDB(Array(samples[(rate / 5)..<(rate * 9 / 10)]))
        let leadOut = rmsDB(Array(decoded[(rate / 5)..<(rate * 9 / 10)]))
        #expect(leadOut < leadIn - 10.0)
    }

    private func rmsDB(_ xs: [Float]) -> Double {
        guard !xs.isEmpty else { return -120 }
        let meanSq = xs.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(xs.count)
        guard meanSq > 0 else { return -120 }
        return 10.0 * log10(meanSq)
    }
}
