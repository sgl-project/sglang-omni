import Foundation
import Testing
@testable import VoxtKit

/// The Swift side of the bridge against the real Go core
/// (build/macos/libvoxtcore.a): no network, no models.
@Suite struct VoxtCoreTests {
    @Test func presetsAndLanguagesComeFromTheGoCore() async throws {
        let core = VoxtCore()
        let presets = try await core.presets()
        #expect(presets.contains { $0.id == "openai" })
        #expect(presets.contains { $0.id == "codex" && $0.signIn == true })
        let speechPresets = try await core.speechPresets()
        #expect(speechPresets.first { $0.id == "openai" }?.models?.contains("gpt-live-transcribe") == true)
        #expect(speechPresets.first { $0.id == "soniox" }?.models?.contains("stt-rt-v6") == true)
        #expect(speechPresets.first { $0.id == "aliyun" }?.models?.contains("qwen3-asr-flash-realtime") == true)
        #expect(speechPresets.first { $0.id == "aliyun" }?.models?.contains("qwen3-asr-flash") == true)
        #expect(speechPresets.first { $0.id == "minimax" }?.defaultModel == "asr-1.0")
        #expect(speechPresets.first { $0.id == "moss" }?.defaultModel == "moss-transcribe-diarize-pro")
        #expect(speechPresets.first { $0.id == "siliconflow" }?.defaultModel == "Qwen/Qwen3-ASR-1.7B")
        #expect(speechPresets.first { $0.id == "openrouter" }?.defaultModel == "qwen/qwen3-asr-1.7b")
        #expect(speechPresets.contains { $0.id == "custom" })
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

    @Test func cancelRPCsExecuteInsideAlreadyCancelledTaskWithoutThrowingCancellationError() async throws {
        let core = VoxtCore()
        let task = Task<Bool, Error> {
            withUnsafeCurrentTask { $0?.cancel() }
            #expect(Task.isCancelled)
            let streamRes = try await core.streamCancel(StreamCancelRequest(streamID: "nonexistent-stream"))
            let summaryRes = try await core.meetingSummarizeCancel(MeetingSummaryCancelRequest(jobID: "nonexistent-job"))
            try await core.codexAuthCancel(CodexAuthCancelRequest(sessionID: "nonexistent-codex"))
            try await core.providerAuthCancel(ProviderAuthCancelRequest(sessionID: "nonexistent-provider"))
            try await core.mcpOAuthCancel(MCPOAuthCancelRequest(sessionID: "nonexistent-mcp"))
            return !streamRes.closed && !summaryRes.cancelled
        }
        let reachedGo = try await task.value
        #expect(reachedGo)
    }

    @Test func wireReplyDecodesRotatedKeyOnErrorAndSuccessEnvelopes() throws {
        let errJSON = Data(#"{"error":{"code":"language_model","message":"upstream 500"},"rotatedKey":"rotated-blob-r2"}"#.utf8)
        let decodedErr = try JSONDecoder().decode(VoxtCore.WireReply<VoxtCore.Done>.self, from: errJSON)
        #expect(decodedErr.result == nil)
        #expect(decodedErr.error?.code == CoreError.languageModel)
        #expect(decodedErr.error?.message == "upstream 500")
        #expect(decodedErr.rotatedKey == "rotated-blob-r2")

        let okJSON = Data(#"{"result":{},"rotatedKey":"rotated-blob-r3"}"#.utf8)
        let decodedOK = try JSONDecoder().decode(VoxtCore.WireReply<VoxtCore.Done>.self, from: okJSON)
        #expect(decodedOK.error == nil)
        #expect(decodedOK.result != nil)
        #expect(decodedOK.rotatedKey == "rotated-blob-r3")

        let errWithKey = CoreError(code: CoreError.languageModel, message: "upstream 500", rotatedKey: decodedErr.rotatedKey)
        #expect(errWithKey.rotatedKey == "rotated-blob-r2")
    }
}
