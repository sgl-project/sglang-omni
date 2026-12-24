import Foundation
import Testing
@testable import VoxtKit

@Suite("Shared Audio Front-End")
struct AudioFrontEndTests {
    @Test func realGoCoreAudioCleanBoostsQuietWhisperAndStripsLowRumble() async throws {
        let rate = Recording.sampleRate
        let total = rate * 5 / 2 // 2.5 s: 1.0 s low rumble + 1.5 s -34 dBFS tone
        let toneAmp = Float(pow(10.0, -34.0 / 20.0) * sqrt(2.0))
        let rumbleAmp = Float(pow(10.0, -24.0 / 20.0) * sqrt(2.0))
        let samples: [Float] = (0..<total).map { i in
            let t = Double(i) / Double(rate)
            var v = rumbleAmp * Float(sin(2.0 * .pi * 30.0 * t))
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
        #expect(res.report.gainDB >= 8.0)

        // Lead 0.2..0.9 s rumble should be strongly attenuated by the shared 80 Hz HPF.
        let leadIn = rmsDB(Array(samples[(rate / 5)..<(rate * 9 / 10)]))
        let leadOut = rmsDB(Array(decoded[(rate / 5)..<(rate * 9 / 10)]))
        #expect(leadOut < leadIn - 10.0)
        #expect(res.report.denoiseBypassed == true)
    }

    @Test func realGoCoreAudioCleanEngagesGTCRNOnNoisyCabinAudio() async throws {
        let rate = Recording.sampleRate
        let total = rate * 5 / 2
        let noiseAmp = Float(pow(10.0, -24.0 / 20.0) * sqrt(3.0))
        let toneAmp = Float(pow(10.0, -18.0 / 20.0) * sqrt(2.0))
        var state: UInt64 = 0x9e37_79b9_7f4a_7c15
        let samples: [Float] = (0..<total).map { i in
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            let u = Float(state & 0xffff_ffff) / Float(0xffff_ffff) * 2 - 1
            var v = noiseAmp * u
            if i >= rate {
                let t = Double(i) / Double(rate)
                v += toneAmp * Float(sin(2.0 * .pi * 360.0 * t))
            }
            return max(-1, min(1, v))
        }
        let pcm = WAV.encodePCM16(samples[...])
        let core = VoxtCore()
        let res = try await core.cleanAudio(AudioCleanRequest(pcmBase64: pcm.base64EncodedString(), sampleRate: rate))
        let decoded = WAV.decodePCM16(try #require(Data(base64Encoded: res.pcmBase64)))

        #expect(decoded.count == samples.count)
        #expect(res.report.denoiseBypassed == false)
        #expect(res.report.denoiseWetMix > 0)
        #expect(res.report.denoiseWetMix <= 0.251)
        #expect(res.report.vadSidechain == true)
        #expect(res.report.noiseDropDB > 0)
    }

    private func rmsDB(_ xs: [Float]) -> Double {
        guard !xs.isEmpty else { return -120 }
        let meanSq = xs.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(xs.count)
        guard meanSq > 0 else { return -120 }
        return 10.0 * log10(meanSq)
    }
}
