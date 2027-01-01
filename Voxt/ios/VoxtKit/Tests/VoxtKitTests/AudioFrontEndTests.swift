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

    @Test func preferredBuiltInMicKeepsSystemDefaultWhenBottomIsOmnidirectionalOnly() {
        let frontOnly = [
            MicRecorder.BuiltInMicCandidate(id: 0, orientation: .bottom, supportedPatterns: [.omnidirectional]),
            MicRecorder.BuiltInMicCandidate(id: 1, orientation: .front, supportedPatterns: [.subcardioid, .omnidirectional]),
        ]
        #expect(MicRecorder.preferredBuiltInMicChoice(from: frontOnly) == nil)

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
        #expect(res.report.denoiseBypassed == true)
        #expect((res.report.denoiseWetMix ?? 0) == 0)

        // Lead 0.2..0.9 s rumble should be strongly attenuated by 95 Hz 4th-order HPF.
        let leadIn = rmsDB(Array(samples[(rate / 5)..<(rate * 9 / 10)]))
        let leadOut = rmsDB(Array(decoded[(rate / 5)..<(rate * 9 / 10)]))
        #expect(leadOut < leadIn - 10.0)
    }

    @Test func realGoCoreAudioCleanEngagesGTCRNOnNoisyCabinWithoutPumping() async throws {
        let rate = Recording.sampleRate
        let total = rate * 2
        let noiseAmp = Float(pow(10.0, -22.0 / 20.0) * sqrt(3.0))
        let toneAmp = Float(pow(10.0, -18.0 / 20.0) * sqrt(2.0))
        var state: UInt64 = 0x1234_5678_9abc_def0
        let samples: [Float] = (0..<total).map { i in
            state ^= state >> 12
            state ^= state << 25
            state ^= state >> 27
            let u = Double(state &* 2685821657736338717) / Double(UInt64.max)
            let w = Float(u * 2.0 - 1.0)
            let t = Double(i) / Double(rate)
            var v = noiseAmp * w + 0.5 * noiseAmp * Float(sin(2.0 * .pi * 90.0 * t))
            if i >= rate {
                v += toneAmp * Float(sin(2.0 * .pi * 440.0 * t))
            }
            return max(-1.0, min(1.0, v))
        }
        let pcm = WAV.encodePCM16(samples[...])
        let core = VoxtCore()
        let res = try await core.cleanAudio(AudioCleanRequest(pcmBase64: pcm.base64EncodedString(), sampleRate: rate))
        let decoded = WAV.decodePCM16(try #require(Data(base64Encoded: res.pcmBase64)))

        #expect(decoded.count == samples.count)
        #expect(res.report.denoiseBypassed == false)
        #expect((res.report.denoiseWetMix ?? 0) > 0.1)
        #expect(res.report.gainDB == 0.0)
        let leadIn = rmsDB(Array(samples[(rate / 5)..<(rate * 9 / 10)]))
        let leadOut = rmsDB(Array(decoded[(rate / 5)..<(rate * 9 / 10)]))
        // Calibrated MaxWet=0.25 suppresses steady noise by ~3.3 dB without speech distortion.
        #expect(leadOut < leadIn - 2.5)
    }

    @Test func multilingualRemoteASREmitsLanguageScriptAnchorPrompt() {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.general.mainLanguage = "zh-Hans"
        settings.general.otherLanguages = ["en"]

        let prompt = VoiceSession.speechPrompt(for: settings, resolvedLanguage: nil)
        #expect(prompt == "Spoken languages: 简体中文, English.")
        // Single-language mode already sends explicit `language`, so no redundant prompt.
        #expect(VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh-Hans") == nil)
    }

    @Test func speechPromptExcludesDictionaryNotesEvenWhenLanguageIsPinned() {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.general.mainLanguage = "zh-Hans"
        settings.dictionary.notes = """
        ## 6. 分类词典
        | 词条 | 说明 |
        |---|---|
        | vLLM | 推理引擎 |
        | Qwen3 | 语音模型 |
        """
        // Eval 1: dictionary.notes belongs strictly to LLM cleanup, NEVER to ASR prompt.
        let pinnedPrompt = VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh-Hans")
        #expect(pinnedPrompt == nil)

        settings.general.otherLanguages = ["en"]
        let multilingualPrompt = VoiceSession.speechPrompt(for: settings, resolvedLanguage: nil)
        #expect(multilingualPrompt == "Spoken languages: 简体中文, English.")
        #expect(multilingualPrompt?.contains("vLLM") != true)
        #expect(multilingualPrompt?.contains("Qwen3") != true)

        // Standalone helper remains available and compacts Markdown cleanly.
        let compacted = VoiceSession.compactDictionaryNotesForASR(settings.dictionary.notes)
        #expect(compacted?.contains("vLLM") == true)
        #expect(compacted?.contains("|---|") == false)
    }

    @Test func audioTrimmerPreservesQuietSpeechWithoutChopping() {
        let rate = Recording.sampleRate
        var samples = [Float](repeating: 0, count: rate * 3) // 3 s
        let floorAmp = Float(pow(10.0, -60.0 / 20.0))
        let quietSpeechAmp = Float(pow(10.0, -45.0 / 20.0) * sqrt(2.0))
        for i in 0..<samples.count {
            samples[i] = floorAmp * Float(sin(Double(i) * 0.21))
            if i >= rate / 2 && i < rate * 5 / 2 {
                samples[i] += quietSpeechAmp * Float(sin(Double(i) * 0.08))
            }
        }
        let trimmed = AudioTrimmer.trimSilence(Recording(samples: samples))
        // Must retain the full 2.0 s of quiet speech (+ padding), never chopping down to < 1.8 s.
        #expect(trimmed.duration >= 1.9)

        // Shopping mall / cafe BGM (~ -38 dBFS floor) + soft trailing speech: must NOT trim at all.
        var mall = [Float](repeating: 0, count: rate * 3)
        let bgmAmp = Float(pow(10.0, -38.0 / 20.0) * sqrt(2.0))
        let softSpeechAmp = Float(pow(10.0, -31.0 / 20.0) * sqrt(2.0))
        for i in 0..<mall.count {
            mall[i] = bgmAmp * Float(sin(Double(i) * 0.17))
            if i >= rate && i < rate * 2 {
                mall[i] += softSpeechAmp * Float(sin(Double(i) * 0.09))
            }
        }
        let mallTrimmed = AudioTrimmer.trimSilence(Recording(samples: mall))
        #expect(mallTrimmed.samples.count == mall.count)
    }

    private func rmsDB(_ xs: [Float]) -> Double {
        guard !xs.isEmpty else { return -120 }
        let meanSq = xs.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(xs.count)
        guard meanSq > 0 else { return -120 }
        return 10.0 * log10(meanSq)
    }
}
