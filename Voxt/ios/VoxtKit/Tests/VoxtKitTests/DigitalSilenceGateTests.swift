import Foundation
import Testing
@testable import VoxtKit

@Suite struct DigitalSilenceGateTests {
    @Test func digitalZeroAndDeadMicAreDetectedAsDigitalSilence() {
        let zeros = [Float](repeating: 0, count: 16_000)
        #expect(AudioSilenceGate.isDigitalSilence(samples: zeros))

        // -72 dBFS dead-mic floor (~0.00025 amplitude)
        let deadMic = (0..<16_000).map { i -> Float in
            Float(sin(Double(i) * 0.1)) * 0.00025
        }
        #expect(AudioSilenceGate.isDigitalSilence(samples: deadMic))
    }

    @Test func softWhisperAndNoisySpeechPassThroughFailOpen() {
        // -52 dBFS soft whisper (~0.0025 peak): MUST NOT be dropped.
        let whisper = (0..<16_000).map { i -> Float in
            Float(sin(Double(i) * 0.1)) * 0.0025
        }
        #expect(!AudioSilenceGate.isDigitalSilence(samples: whisper))

        // -25 dBFS noisy clip (~0.056 peak): MUST NOT be dropped.
        let noisy = (0..<16_000).map { i -> Float in
            Float(sin(Double(i) * 0.25)) * 0.056
        }
        #expect(!AudioSilenceGate.isDigitalSilence(samples: noisy))
    }
}
