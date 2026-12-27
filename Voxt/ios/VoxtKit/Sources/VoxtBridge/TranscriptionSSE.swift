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

    /// Reports whether an HTTP 400/422 response explicitly rejects the `stream` multipart parameter.
    public static func isUnsupportedStreamParameterError(statusCode: Int, body: String) -> Bool {
        guard statusCode == 400 || statusCode == 422 else { return false }
        let lower = body.lowercased()
        guard lower.contains("stream") else { return false }
        let markers = [
            "unsupported", "unknown", "unrecognized", "unexpected",
            "not allowed", "not supported", "invalid parameter",
            "extra field", "does not support",
        ]
        return markers.contains(where: { lower.contains($0) })
    }
}

/// Thread-safe in-process cache of `(endpoint, model)` pairs that explicitly rejected `stream=true`.
public final class UnsupportedHTTPStreamCache: @unchecked Sendable {
    public static let shared = UnsupportedHTTPStreamCache()

    private let lock = NSLock()
    private var rejectedKeys: Set<String> = []

    public init() {}

    private func key(endpoint: String, model: String) -> String {
        let ep = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let m = model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return "\(ep)|\(m)"
    }

    public func isUnsupported(endpoint: String, model: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return rejectedKeys.contains(key(endpoint: endpoint, model: model))
    }

    public func markUnsupported(endpoint: String, model: String) {
        lock.lock()
        defer { lock.unlock() }
        rejectedKeys.insert(key(endpoint: endpoint, model: model))
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        rejectedKeys.removeAll()
    }
}
