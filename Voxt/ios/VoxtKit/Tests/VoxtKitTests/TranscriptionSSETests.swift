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
}
