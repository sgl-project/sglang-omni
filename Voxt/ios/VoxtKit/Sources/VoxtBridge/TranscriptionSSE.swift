import Foundation

/// Parses OpenAI-compatible and MOSS `/v1/audio/transcriptions` Server-Sent Events
/// (`task.created`, `transcript.text.delta`, `transcript.segment.done`,
/// `transcript.text.segment`, `transcript.text.done`, `[DONE]`, and `error`).
public struct OpenAITranscriptionSSEParser: Sendable {
    public struct StreamError: Error, LocalizedError, Equatable, Sendable {
        public let code: String?
        public let message: String

        public init(code: String? = nil, message: String) {
            self.code = code
            self.message = message
        }

        public var errorDescription: String? {
            if let code, !code.isEmpty, !message.contains(code) {
                return "\(message) (\(code))"
            }
            return message
        }
    }

    private struct EventEnvelope: Decodable {
        struct ErrorBody: Decodable {
            let code: String?
            let message: String?
        }
        let type: String?
        let delta: String?
        let text: String?
        let error: ErrorBody?
    }

    private var deltaBuffer = ""
    private var segmentTexts: [String] = []
    private var doneText: String?
    public private(set) var finished = false

    public init() {}

    /// Feeds one SSE line. Returns the cumulative partial transcript when a new delta arrives.
    public mutating func feed(line rawLine: String) throws -> String? {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty,
              !line.hasPrefix(":"),
              !line.hasPrefix("event:"),
              !line.hasPrefix("id:"),
              !line.hasPrefix("retry:"),
              line.hasPrefix("data:") else {
            return nil
        }
        let payload = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
        guard !payload.isEmpty else { return nil }
        if payload == "[DONE]" {
            finished = true
            return nil
        }
        guard let data = payload.data(using: .utf8),
              let ev = try? JSONDecoder().decode(EventEnvelope.self, from: data) else {
            return nil
        }
        if ev.type == "error" || ev.error != nil {
            let msg = ev.error?.message?.trimmingCharacters(in: .whitespacesAndNewlines)
            throw StreamError(code: ev.error?.code, message: (msg?.isEmpty == false ? msg! : payload))
        }
        switch ev.type {
        case "transcript.text.delta":
            if let delta = ev.delta, !delta.isEmpty {
                deltaBuffer.append(delta)
                return deltaBuffer
            }
        case "transcript.segment.done", "transcript.text.segment":
            if let text = ev.text?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty {
                segmentTexts.append(text)
            }
        case "transcript.text.done":
            if let text = ev.text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                doneText = text
            }
            finished = true
        default:
            break
        }
        return nil
    }

    /// Returns the best final transcript from `transcript.text.done`, accumulated deltas, or segments.
    public func finalText() -> String {
        if let doneText, !doneText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return doneText
        }
        if !deltaBuffer.isEmpty {
            return deltaBuffer
        }
        return segmentTexts.joined(separator: " ")
    }
}
