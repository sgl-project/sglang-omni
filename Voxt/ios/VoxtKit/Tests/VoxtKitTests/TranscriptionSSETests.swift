import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit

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

    @Test func resolvedASRPlanDecodesSpeechTransportFieldsWithBackwardCompatibleDefaults() throws {
        let withStream = #"{"preset":"moss","model":"moss-transcribe-diarize-pro","transport":"http_multipart","stream":false,"responseStream":true,"supportedTransports":["sse","batch"],"resolvedTransport":"sse","endpoint":"https://api.mosi.cn/v1/audio/transcriptions","supportsContext":false,"batchCodec":"m4a"}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ResolvedASRPlan.self, from: withStream)
        #expect(decoded.responseStream == true)
        #expect(decoded.stream == false)
        #expect(decoded.supportedTransports == ["sse", "batch"])
        #expect(decoded.resolvedTransport == "sse")

        let legacy = #"{"preset":"moss","model":"moss-transcribe-diarize-pro","transport":"http_multipart","stream":false,"endpoint":"https://api.mosi.cn/v1/audio/transcriptions","supportsContext":false,"batchCodec":"m4a"}"#.data(using: .utf8)!
        let decodedLegacy = try JSONDecoder().decode(ResolvedASRPlan.self, from: legacy)
        #expect(decodedLegacy.responseStream == false)
        #expect(decodedLegacy.supportedTransports == nil)
        #expect(decodedLegacy.resolvedTransport == nil)
    }

    @Test func speechTransportDecodesStandardAndLegacyValues() throws {
        let dec = JSONDecoder()
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""""#.utf8)) == .automatic)
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""websocket""#.utf8)) == .websocket)
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""sse""#.utf8)) == .sse)
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""batch""#.utf8)) == .batch)
        // Legacy aliases from Build 150 / c3f6593bf
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""automatic""#.utf8)) == .automatic)
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""realtimeWebSocket""#.utf8)) == .websocket)
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""httpStream""#.utf8)) == .sse)
        #expect(try dec.decode(SpeechTransport.self, from: Data(#""httpBatch""#.utf8)) == .batch)

        // ExperimentalKeyboardMicConfig round-trips speechTransport and decodes legacy speechTransportMode.
        let cfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "moss",
            speechModel: "moss-transcribe-diarize-pro",
            liveStreamingEnabled: true,
            speechTransport: .sse
        )
        let encoded = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: encoded)
        #expect(decoded.speechTransport == .sse)

        let legacyCfg = #"{"enabled":true,"speechEngine":"remote","speechPreset":"moss","speechModel":"moss-transcribe-diarize-pro","speechTransportMode":"httpStream"}"#
        let decodedLegacyCfg = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data(legacyCfg.utf8))
        #expect(decodedLegacyCfg.speechTransport == .sse)

        let emptyCfg = #"{"enabled":true,"speechEngine":"remote","speechPreset":"moss","speechModel":"moss-transcribe-diarize-pro"}"#
        let decodedEmpty = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data(emptyCfg.utf8))
        #expect(decodedEmpty.speechTransport == .automatic)
    }

    @Test func savedProviderProfilePreservesSpeechTransportAcrossSyncAndLegacyDecode() throws {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.speech.preset = "moss"
        settings.speech.model = "moss-transcribe-diarize-pro"
        settings.upsertSavedSpeechService(SavedProviderProfile(
            id: "moss",
            preset: "moss",
            endpoint: "https://api.mosi.cn/v1/audio/transcriptions",
            model: "moss-transcribe-diarize-pro",
            speechTransport: .sse
        ), activate: false)

        #expect(settings.savedSpeechTransport(forSlotID: "moss") == .sse)
        #expect(settings.activeSpeechProfile.speechTransport == .sse)
        settings.syncCurrentSpeechToSaved()
        #expect(settings.savedSpeechTransport(forSlotID: "moss") == .sse)

        let legacyJSON = #"{"id":"moss","preset":"moss","model":"moss-transcribe-diarize-pro","speechTransportMode":"httpStream"}"#
        let legacyProfile = try JSONDecoder().decode(SavedProviderProfile.self, from: Data(legacyJSON.utf8))
        #expect(legacyProfile.speechTransport == .sse)

        let encoded = try JSONEncoder().encode(legacyProfile)
        let encodedText = String(decoding: encoded, as: UTF8.self)
        #expect(encodedText.contains(#""speechTransport":"sse""#))
        #expect(!encodedText.contains("speechTransportMode"))
    }
}
