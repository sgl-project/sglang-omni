import Foundation
import Testing
@testable import VoxtBridge

struct TranscriptionSSETests {
    @Test func parsesMOSSAndOpenAISSEEventsIncrementally() throws {
        var parser = OpenAITranscriptionSSEParser()
        var partials: [String] = []

        let lines = [
            "data: {\"type\":\"task.created\",\"task_id\":\"cf9a\",\"status\":\"PROCESSING\"}",
            "",
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"今天\"}",
            "",
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"下午三点开会。\"}",
            "",
            "data: {\"type\":\"transcript.segment.done\",\"speaker\":\"S01\",\"start\":0.35,\"end\":6.52,\"text\":\"今天下午三点开会。\"}",
            "",
            "data: {\"type\":\"transcript.text.done\",\"text\":\"今天下午三点开会。Please send notes.\"}",
            "",
        ]
        for line in lines {
            if let delta = try parser.feed(line: line), !delta.isEmpty {
                partials.append(delta)
            }
        }
        #expect(partials == ["今天", "今天下午三点开会。"])
        #expect(parser.finalText() == "今天下午三点开会。Please send notes.")
    }

    @Test func fallsBackToAccumulatedDeltasAndSegmentsWithoutDoneEvent() throws {
        var deltaOnly = OpenAITranscriptionSSEParser()
        _ = try deltaOnly.feed(line: "data: {\"type\":\"transcript.text.delta\",\"delta\":\"Hello \"}")
        _ = try deltaOnly.feed(line: "data: {\"type\":\"transcript.text.delta\",\"delta\":\"world\"}")
        _ = try deltaOnly.feed(line: "data: [DONE]")
        #expect(deltaOnly.finalText() == "Hello world")

        var segOnly = OpenAITranscriptionSSEParser()
        _ = try segOnly.feed(line: "data: {\"type\":\"transcript.text.segment\",\"text\":\"First sentence.\"}")
        _ = try segOnly.feed(line: "data: {\"type\":\"transcript.segment.done\",\"text\":\"Second sentence.\"}")
        #expect(segOnly.finalText() == "First sentence. Second sentence.")
    }

    @Test func surfacesSSEErrorEventsInsteadOfSwallowing() {
        var parser = OpenAITranscriptionSSEParser()
        #expect(throws: OpenAITranscriptionSSEParser.StreamError.self) {
            _ = try parser.feed(line: "data: {\"type\":\"error\",\"error\":{\"message\":\"upstream decoder failed\"}}")
        }
    }

    @Test func detectsUnsupportedStreamParameterErrorsWithoutTouchingAuthOr5xx() {
        #expect(OpenAITranscriptionSSEParser.isUnsupportedStreamParameterError(
            statusCode: 400,
            body: #"{"error":{"message":"Unsupported parameter: 'stream' is not supported for whisper-1"}}"#
        ))
        #expect(OpenAITranscriptionSSEParser.isUnsupportedStreamParameterError(
            statusCode: 422,
            body: #"{"detail":"unknown field stream"}"#
        ))
        #expect(!OpenAITranscriptionSSEParser.isUnsupportedStreamParameterError(
            statusCode: 401,
            body: #"{"error":{"message":"invalid api key"}}"#
        ))
        #expect(!OpenAITranscriptionSSEParser.isUnsupportedStreamParameterError(
            statusCode: 400,
            body: #"{"error":{"message":"audio file too short"}}"#
        ))
        #expect(!OpenAITranscriptionSSEParser.isUnsupportedStreamParameterError(
            statusCode: 500,
            body: #"{"error":{"message":"stream timeout"}}"#
        ))
    }

    @Test func resolvedASRPlanDecodesResponseStreamWithBackwardCompatibleDefault() throws {
        let withStream = #"{"preset":"moss","model":"moss-transcribe-diarize-pro","transport":"http_multipart","stream":false,"responseStream":true,"endpoint":"https://api.mosi.cn/v1/audio/transcriptions","supportsContext":false,"batchCodec":"m4a"}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ResolvedASRPlan.self, from: withStream)
        #expect(decoded.responseStream == true)
        #expect(decoded.stream == false)

        let legacy = #"{"preset":"moss","model":"moss-transcribe-diarize-pro","transport":"http_multipart","stream":false,"endpoint":"https://api.mosi.cn/v1/audio/transcriptions","supportsContext":false,"batchCodec":"m4a"}"#.data(using: .utf8)!
        let decodedLegacy = try JSONDecoder().decode(ResolvedASRPlan.self, from: legacy)
        #expect(decodedLegacy.responseStream == false)
    }

    @Test func speechTransportModeCapabilitiesAndResolution() throws {
        // Capability matrix matches real backend protocol support.
        #expect(SpeechTransportMode.supportedModes(forPreset: "openai", model: "gpt-4o-mini-transcribe") == [.realtimeWebSocket, .httpStream, .httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "openai", model: "whisper-1") == [.httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "moss", model: "moss-transcribe-diarize-pro") == [.httpStream, .httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "mistral", model: "voxtral-mini-transcribe-3-0") == [.httpStream, .httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "custom", endpoint: "https://relay.example.com/v1", model: "custom-stt") == [.httpStream, .httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "groq", model: "whisper-large-v3-turbo") == [.httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "zhipu", model: "glm-asr-2512") == [.httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "minimax", model: "asr-1.0") == [.httpBatch])
        #expect(SpeechTransportMode.supportedModes(forPreset: "gemini", model: "gemini-3.5-transcribe-live") == [.realtimeWebSocket])
        #expect(SpeechTransportMode.supportedModes(forPreset: "aliyun", model: "fun-asr-realtime") == [.realtimeWebSocket])

        // Resolution rules: automatic respects global streaming, explicit valid override wins, unsupported override falls back safely.
        let oai3 = SpeechTransportMode.supportedModes(forPreset: "openai", model: "gpt-4o-mini-transcribe")
        #expect(SpeechTransportMode.resolve(supported: oai3, globalStreamingEnabled: true, override: .automatic) == .realtimeWebSocket)
        #expect(SpeechTransportMode.resolve(supported: oai3, globalStreamingEnabled: false, override: .automatic) == .httpBatch)
        #expect(SpeechTransportMode.resolve(supported: oai3, globalStreamingEnabled: true, override: .httpStream) == .httpStream)
        #expect(SpeechTransportMode.resolve(supported: oai3, globalStreamingEnabled: true, override: .httpBatch) == .httpBatch)
        #expect(SpeechTransportMode.resolve(supported: oai3, globalStreamingEnabled: false, override: .realtimeWebSocket) == .realtimeWebSocket)

        let moss2 = SpeechTransportMode.supportedModes(forPreset: "moss", model: "moss-transcribe-diarize-pro")
        #expect(SpeechTransportMode.resolve(supported: moss2, globalStreamingEnabled: true, override: .automatic) == .httpStream)
        #expect(SpeechTransportMode.resolve(supported: moss2, globalStreamingEnabled: false, override: .automatic) == .httpBatch)
        #expect(SpeechTransportMode.resolve(supported: moss2, globalStreamingEnabled: true, override: .realtimeWebSocket) == .httpStream)

        let gemini1 = SpeechTransportMode.supportedModes(forPreset: "gemini", model: "gemini-3.5-transcribe-live")
        #expect(SpeechTransportMode.resolve(supported: gemini1, globalStreamingEnabled: false, override: .httpBatch) == .realtimeWebSocket)

        // ExperimentalKeyboardMicConfig round-trips speechTransportMode and decodes legacy JSON as .automatic.
        let cfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "moss",
            speechModel: "moss-transcribe-diarize-pro",
            liveStreamingEnabled: true,
            speechTransportMode: .httpBatch
        )
        #expect(cfg.resolvedSpeechTransportMode == .httpBatch)
        let encoded = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: encoded)
        #expect(decoded.speechTransportMode == .httpBatch)
        #expect(decoded.resolvedSpeechTransportMode == .httpBatch)

        let legacyCfg = #"{"enabled":true,"speechEngine":"remote","speechPreset":"moss","speechModel":"moss-transcribe-diarize-pro"}"#
        let decodedLegacyCfg = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data(legacyCfg.utf8))
        #expect(decodedLegacyCfg.speechTransportMode == .automatic)
        #expect(decodedLegacyCfg.resolvedSpeechTransportMode == .httpStream)
    }
}
