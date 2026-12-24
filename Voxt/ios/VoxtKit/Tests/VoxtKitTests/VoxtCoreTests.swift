import Testing
@testable import VoxtKit

/// The Swift side of the bridge against the real Go core
/// (build/macos/libvoxtcore.a): no network, no models.
@Suite struct VoxtCoreTests {
    @Test func presetsAndLanguagesComeFromTheGoCore() async throws {
        let core = VoxtCore()
        let presets = try await core.presets()
        #expect(presets.contains { $0.id == "openai" })
        #expect(!presets.contains { $0.id == "codex" })
        let speechPresets = try await core.speechPresets()
        let upload = try #require(speechPresets.first { $0.id == "openai" })
        let live = try #require(speechPresets.first { $0.id == "openai-live" })
        #expect(upload.keyOptional == true)
        #expect(live.keyOptional != true)
        #expect(upload.models?.contains("gpt-live-transcribe") == false)
        #expect(live.models == ["gpt-live-transcribe"])
        #expect(live.name == "OpenAI Live Transcribe")
        #expect(live.defaultModel == "gpt-live-transcribe")
        #expect(live.endpoint == "wss://api.openai.com/v1/realtime?intent=transcription")
        #expect(speechPresets.first { $0.id == "aliyun" }?.models?.contains("qwen3-asr-flash-realtime") == true)
        let muse = try #require(speechPresets.first { $0.id == "muse" })
        #expect(muse.name == "Meta Muse Voice")
        #expect(muse.defaultModel == "muse-voice-transcribe-1.0")
        #expect(muse.endpoint == "wss://api.meta.ai/v1/asr/realtime")
        let languages = try await core.languages()
        #expect(languages.first { $0.code == "zh" }?.chinese == "中文")
    }

    @Test func processWithoutCleanupExpandsSnippetsInGo() async throws {
        let result = try await VoxtCore().process(ProcessRequest(
            task: "transcribe", text: "write to my email address", mainLanguage: "en",
            feature: CoreFeature(cleanup: false),
            snippets: [Snippet(trigger: "my email address", text: "me@example.com")],
            provider: CoreProvider(preset: "custom")
        ))
        #expect(result.text.contains("me@example.com"), "\(result.text)")
    }

    @Test func errorsKeepTheirCode() async {
        await #expect(throws: CoreError(code: CoreError.noText, message: "voxtcore: nothing to process")) {
            try await VoxtCore().process(ProcessRequest(
                task: "transcribe", text: " ", mainLanguage: "en",
                feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom")
            ))
        }
    }

    @Test func cancelledTaskAbortsBeforeCallingGo() async {
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await VoxtCore().presets()
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
    }
}
