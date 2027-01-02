import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

@Suite("Build 94 UX Improvements")
struct Build94UXTests {
    // MARK: - 1. Voice Insights unified units

    @Test("VoiceInsightsCard adds Chinese unit 字 and converts >=60 min saved into hours + minutes")
    func voiceInsightsUnifiedUnits() {
        #expect(VoiceInsightsCard.formattedWordCount(22_179, language: "zh-Hans") == "22,179 字")
        #expect(VoiceInsightsCard.formattedWordCount(22_179, language: "en") == "22,179")

        // < 60 min stays in minutes
        #expect(VoiceInsightsCard.formattedMinutesSaved(42, language: "zh-Hans") == "42 分钟")
        #expect(VoiceInsightsCard.formattedMinutesSaved(42, language: "en") == "42 min")

        // >= 60 min switches to unified hours + minutes (matching speaking time)
        #expect(VoiceInsightsCard.formattedMinutesSaved(456, language: "zh-Hans") == "7 小时 36 分")
        #expect(VoiceInsightsCard.formattedMinutesSaved(456, language: "en") == "7 h 36 m")

        // Exact hour boundary omits 0 minutes
        #expect(VoiceInsightsCard.formattedMinutesSaved(120, language: "zh-Hans") == "2 小时")
        #expect(VoiceInsightsCard.formattedMinutesSaved(120, language: "en") == "2 h")
    }

    // MARK: - 2. Model Providers explicit Add Service (no ghost auto-save + multiple custom OpenAI-compatible)

    @MainActor
    @Test("Explicit saveNewSpeechService adds multiple named OpenAI-compatible providers and saves keys only on commit")
    func explicitAddMultipleCustomSpeechServices() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-b94-providers-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let keys = MemoryKeyStore()
        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )

        // Initial active preset is untouched before explicit save
        let initialCount = model.settings.savedSpeechServices.count
        model.saveNewSpeechService(
            presetID: "soniox",
            label: "",
            endpoint: "",
            model: "stt-rt-v6",
            appID: "",
            apiKey: "sk-soniox-1"
        )
        #expect(model.settings.speech.preset == "soniox")
        #expect(keys.key(KeyAccount.speech("soniox")) == "sk-soniox-1")

        // Add two independently named OpenAI-compatible services
        model.saveNewSpeechService(
            presetID: "custom",
            label: "Groq Whisper",
            endpoint: "https://api.groq.com/openai/v1",
            model: "whisper-large-v3-turbo",
            appID: "",
            apiKey: "gsk-test-groq"
        )
        let groqID = model.settings.speech.preset
        #expect(SavedProviderProfile.isCustomID(groqID))
        #expect(model.displayName(forSpeechProfile: model.settings.activeSpeechProfile) == "Groq Whisper")
        #expect(keys.key(KeyAccount.speech(groqID)) == "gsk-test-groq")

        model.saveNewSpeechService(
            presetID: "custom",
            label: "本地 vLLM",
            endpoint: "http://192.168.1.20:8000/v1",
            model: "Qwen3-ASR",
            appID: "",
            apiKey: "vllm-local-key"
        )
        let vllmID = model.settings.speech.preset
        #expect(SavedProviderProfile.isCustomID(vllmID))
        #expect(vllmID != groqID)
        #expect(model.displayName(forSpeechProfile: model.settings.activeSpeechProfile) == "本地 vLLM")
        #expect(keys.key(KeyAccount.speech(vllmID)) == "vllm-local-key")
        #expect(model.settings.savedSpeechServices.count >= max(3, initialCount + 2))
    }

    @MainActor
    @Test("Explicit saveNewLanguageModel adds multiple named OpenAI-compatible LLM services cleanly")
    func explicitAddMultipleCustomLanguageModels() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-b94-llm-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let keys = MemoryKeyStore()
        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )

        model.saveNewLanguageModel(
            presetID: "custom",
            label: "Company Gateway",
            baseURL: "https://llm.example.com/v1",
            model: "gpt-4o-mini",
            apiKey: "sk-gw-1"
        )
        let id1 = model.settings.languageModel.preset
        model.saveNewLanguageModel(
            presetID: "custom",
            label: "Local Ollama",
            baseURL: "http://127.0.0.1:11434/v1",
            model: "qwen3:8b",
            apiKey: ""
        )
        let id2 = model.settings.languageModel.preset
        #expect(id1 != id2)
        #expect(keys.key(KeyAccount.languageModel(id1)) == "sk-gw-1")
        #expect(model.displayName(forLanguageModelProfile: model.settings.activeLanguageModelProfile) == "Local Ollama")
    }

    // MARK: - 3. Keyboard route awareness & 1-tap voxt://settings/mic deep-link

    @Test("DictationChannel and RootView route voxt://settings/mic directly to Settings tab")
    func keyboardMicSettingsDeepLink() {
        let url = DictationChannel.keyboardMicSettingsURL
        #expect(url.absoluteString == "voxt://settings/mic")
        #expect(DictationChannel.isKeyboardMicSettings(url))
        #expect(!DictationChannel.isKeyboardMicSettings(DictationChannel.startURL))
        #expect(RootView.targetTab(for: url) == 2)
    }

    @MainActor
    @Test("AppModel reports honest keyboard route status without misleading 持续录音 label")
    func keyboardRouteStatusLabel() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-b94-kb-status-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let previousLang = UILanguage.current
        defer { UILanguage.current = previousLang }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )
        model.settings.general.language = "zh-Hans"
        UILanguage.current = "zh-Hans"
        _ = model.saveKey("sk-test-soniox", for: KeyAccount.speech("soniox"))
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "soniox"

        // Default off: neither ready nor direct mic
        model.settings.keyboard.ready = false
        model.settings.developer.experimentalInKeyboardMic = false
        #expect(model.keyboardSettingsStatusLabel == "已关闭")

        // Background mic enabled (single toggle OFF, ready ON)
        model.settings.keyboard.ready = true
        #expect(model.keyboardSettingsStatusLabel == "后台收音")
        #expect(!model.keyboardSettingsStatusLabel.contains("持续录音"))

        // In-keyboard mic toggle ON
        model.settings.developer.experimentalInKeyboardMic = true
        #expect(model.keyboardSettingsStatusLabel == "键盘内直录")
    }

    @MainActor
    @Test("KeyboardModel.openKeyboardMicSettings opens voxt://settings/mic and clears paused-while-closed pill")
    func keyboardOpenMicSettingsDeepLink() {
        var openedURLs: [URL] = []
        let model = KeyboardModel(
            channel: nil,
            input: FakeInput(),
            openApp: { openedURLs.append($0) }
        )
        model.openKeyboardMicSettings()
        #expect(openedURLs == [DictationChannel.keyboardMicSettingsURL])
        #expect(!model.showPausedWhileClosedPill)
    }
}
