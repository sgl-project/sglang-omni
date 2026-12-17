import Foundation

/// voxtnew-ane's input: frames of [op: 1 byte][stream: 1 byte][length: UInt32 LE][payload].
///
///   O  open the stream; payload: its language ("zh", "en", "ja"…; empty: zh), then optionally a newline
///      and a meeting's key: a merged stream goes on with the speakers of the last ended stream with that key
///   A  audio for the stream: PCM16LE mono at 16 kHz
///   S  audio for a merged meeting stream: PCM16LE stereo at 16 kHz, already aligned;
///      left is the microphone, right is the system audio. The two are mixed before
///      recognition. Partials and pieces carry the speaker and whether it is the local user.
///   C  which channels of a merged stream carry audio; payload: 1 byte, bit 0 the microphone, bit 1 the
///      system audio (both until the first C). A channel without audio is not analysed.
///   F  finish the stream; its final event follows
///   X  abandon the stream; no more events are sent for it
public enum ANECommand: Equatable, Sendable {
    case open(stream: Int, lang: String, speakers: String = "")
    case audio(stream: Int, pcm: Data)
    case stereo(stream: Int, pcm: Data)
    case channels(stream: Int, mic: Bool, system: Bool)
    case finish(stream: Int)
    case abandon(stream: Int)
}

/// Cuts the input into commands as its bytes arrive; unknown ops are skipped.
public struct ANEFrameReader: Sendable {
    private var buffer = Data()

    public init() {}

    public mutating func feed(_ data: Data) -> [ANECommand] {
        buffer.append(data)
        var out: [ANECommand] = []
        var at = buffer.startIndex
        while buffer.endIndex - at >= 6 {
            let op = buffer[at], stream = Int(buffer[at + 1])
            let n = (0..<4).reduce(0) { $0 | Int(buffer[at + 2 + $1]) << (8 * $1) }
            guard buffer.endIndex - at - 6 >= n else { break }
            let payload = Data(buffer[(at + 6)..<(at + 6 + n)])
            at += 6 + n
            switch op {
            case UInt8(ascii: "O"):
                let p = String(decoding: payload, as: UTF8.self).split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false)
                out.append(.open(stream: stream, lang: String(p[0]), speakers: p.count > 1 ? String(p[1]) : ""))
            case UInt8(ascii: "A"): out.append(.audio(stream: stream, pcm: payload))
            case UInt8(ascii: "S"): out.append(.stereo(stream: stream, pcm: payload))
            case UInt8(ascii: "C"):
                let m = payload.first ?? 3
                out.append(.channels(stream: stream, mic: m & 1 != 0, system: m & 2 != 0))
            case UInt8(ascii: "F"): out.append(.finish(stream: stream))
            case UInt8(ascii: "X"): out.append(.abandon(stream: stream))
            default: break
            }
        }
        buffer = Data(buffer[at...])
        return out
    }

    /// A frame of op for stream (the host's side, for tests).
    public static func frame(_ op: Character, stream: Int, _ payload: Data = Data()) -> Data {
        var d = Data([op.asciiValue!, UInt8(stream)])
        withUnsafeBytes(of: UInt32(payload.count).littleEndian) { d.append(contentsOf: $0) }
        return d + payload
    }
}

/// voxtnew-ane's output, one JSON object per line:
///
///   {"ev":"ready",…}                          the models are loaded (with their details)
///   {"ev":"partial","stream":n,"text":…[,"speaker":k,"me":b]}
///                                             the whole text so far; on a stereo stream,
///                                             speaker/me are for the open sentence
///   {"ev":"piece","stream":n,"text":…,"start":s,"end":s[,"speaker":k,"me":b]}
///                                             a sentence is final; text holds all final
///                                             sentences so far; start/end are the sentence
///                                             bounds in stream seconds
///   {"ev":"final","stream":n,"text":…,"lang":…}   the stream's whole text, its last event
///   {"ev":"error","stream":n,"msg":…}         the stream failed, its last event
///
/// After a piece, every later partial, piece and final of the stream starts with that piece's text.
public enum ANEEvent: Equatable, Sendable {
    case ready(info: [String: String])
    case partial(stream: Int, text: String, speaker: Int? = nil, me: Bool? = nil)
    case piece(stream: Int, text: String, start: Double, end: Double, speaker: Int? = nil, me: Bool? = nil)
    case final(stream: Int, text: String, lang: String)
    case error(stream: Int, message: String)

    /// The event's JSON line, without its newline.
    public var json: Data {
        var o: [String: Any]
        switch self {
        case .ready(let info): o = info.merging(["ev": "ready"]) { a, _ in a }
        case .partial(let s, let t, let k, let me):
            o = ["ev": "partial", "stream": s, "text": t]
            if let k { o["speaker"] = k }
            if let me { o["me"] = me }
        case .piece(let s, let t, let a, let b, let k, let me):
            o = ["ev": "piece", "stream": s, "text": t, "start": millis(a), "end": millis(b)]
            if let k { o["speaker"] = k }
            if let me { o["me"] = me }
        case .final(let s, let t, let l): o = ["ev": "final", "stream": s, "text": t, "lang": l]
        case .error(let s, let m): o = ["ev": "error", "stream": s, "msg": m]
        }
        return (try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys])) ?? Data()
    }

    /// Seconds rounded to milliseconds and written in decimal ("0.7", not 0.69999…).
    private func millis(_ s: Double) -> NSDecimalNumber {
        NSDecimalNumber(string: String(format: "%.3f", s), locale: Locale(identifier: "en_US_POSIX"))
    }
}
