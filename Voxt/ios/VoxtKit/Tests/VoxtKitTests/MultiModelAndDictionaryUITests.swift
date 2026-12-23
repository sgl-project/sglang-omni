import Foundation
import SwiftUI
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@MainActor
@Suite("WANG-320 Dictionary System 1 & Multi-Model Settings")
struct MultiModelAndDictionaryUITests {
    @Test func speechPresetDecodesDeclarativeContextCapabilityFromGoJSON() throws {
        let json = """
        [
          {"id":"soniox","name":"Soniox","supportsContext":true,"maxPromptBytes":10000,"defaultModel":"stt-rt-v6"},
          {"id":"openai","name":"OpenAI Transcribe","supportsContext":true,"maxPromptBytes":800,"defaultModel":"gpt-4o-mini-transcribe"},
          {"id":"siliconflow","name":"SiliconFlow","supportsContext":false,"defaultModel":"Qwen/Qwen3-ASR-1.7B"},
          {"id":"custom","name":"OpenAI-compatible","supportsContext":true,"maxPromptBytes":800}
        ]
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode([SpeechPreset].self, from: json)
        #expect(decoded.count == 4)
        #expect(decoded[0].supportsContext == true && decoded[0].maxPromptBytes == 10000)
        #expect(decoded[1].supportsContext == true && decoded[1].maxPromptBytes == 800)
        #expect(decoded[2].supportsContext == false)
        #expect(decoded[3].supportsContext == true && decoded[3].maxPromptBytes == 800)
    }

    @Test func speechContextCapabilityClassifiesEnginesHonestly() {
        let soniox = SpeechPreset(id: "soniox", name: "Soniox", supportsContext: true, maxPromptBytes: 10000)
        let openai = SpeechPreset(id: "openai", name: "OpenAI Transcribe", supportsContext: true, maxPromptBytes: 800)
        let siliconflow = SpeechPreset(id: "siliconflow", name: "SiliconFlow", supportsContext: false)
        let aliyun = SpeechPreset(id: "aliyun", name: "Aliyun Bailian ASR", supportsContext: true, maxPromptBytes: 800)

        #expect(SpeechContextCapability.resolve(engine: .onDevice, preset: soniox) == .unsupported)
        #expect(SpeechContextCapability.resolve(engine: .remote, preset: soniox) == .supported)
        #expect(SpeechContextCapability.resolve(engine: .remote, preset: openai) == .sharedCap(bytes: 800))
        #expect(SpeechContextCapability.resolve(engine: .remote, preset: siliconflow) == .unsupported)
        #expect(SpeechContextCapability.resolve(engine: .remote, preset: aliyun) == .sharedCap(bytes: 800))
    }

    @Test func appModelResolvesMultiCustomSlotsAndPreservesFieldsAcrossPresetSwitches() {
        let dir = scratchDirectory()
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: DictationChannel(directory: dir, name: "test.multimodel.\(UUID().uuidString)"),
            microphoneAllowed: { true }
        )

        // Configure OpenAI speech, switch to Soniox, add custom + custom-2, switch back to OpenAI: zero wipe!
        model.settings.speech.engine = .remote
        model.selectSpeechPreset("openai")
        model.settings.speech.model = "gpt-4o-transcribe"
        model.syncCurrentSpeechProfile()

        model.selectSpeechPreset("soniox")
        model.settings.speech.model = "stt-rt-v6"
        model.syncCurrentSpeechProfile()

        let c1 = model.addCustomSpeechService(label: "Self-hosted Whisper", endpoint: "https://asr1.example.com/v1/audio/transcriptions", model: "whisper-v3")
        let c2 = model.addCustomSpeechService(label: "Lab Qwen ASR", endpoint: "https://asr2.example.com/v1/audio/transcriptions", model: "qwen3-asr")
        #expect(c1.id == "custom")
        #expect(c2.id == "custom-2")
        #expect(model.settings.speech.preset == "custom-2")
        #expect(model.displayName(forSpeechProfile: c2) == "Lab Qwen ASR")

        // Switch back to OpenAI -> original model preserved!
        model.selectSpeechService(id: "openai")
        #expect(model.settings.speech.preset == "openai")
        #expect(model.settings.speech.model == "gpt-4o-transcribe")

        // Same for Language Models: switching presets preserves baseURL and model, supports custom-2.
        model.selectLanguageModelPreset("deepseek")
        model.settings.languageModel.model = "deepseek-chat"
        model.syncCurrentLanguageModelProfile()

        let lmCustom = model.addCustomLanguageModel(label: "Local vLLM", baseURL: "https://vllm.local/v1", model: "qwen3-32b")
        #expect(lmCustom.id == "custom")
        #expect(model.displayName(forLanguageModelProfile: lmCustom) == "Local vLLM")

        model.selectLanguageModel(id: "deepseek")
        #expect(model.settings.languageModel.preset == "deepseek")
        #expect(model.settings.languageModel.model == "deepseek-chat")
    }
}
