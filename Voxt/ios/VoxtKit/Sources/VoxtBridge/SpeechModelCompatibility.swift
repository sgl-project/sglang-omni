import Foundation

/// Single source of truth for speech-to-text (ASR) model compatibility checks,
/// shared by both `VoxtKit` (main app / model discovery / self-healing) and
/// `VoxtKeyboard` (direct streaming without linking Go core).
public enum SpeechModelCompatibility {
    public static let speechModelTokens = [
        "whisper",
        "transcribe",
        "asr",
        "stt",
        "voxtral",
        "sensevoice",
        "paraformer",
        "scribe",
        "nova-",
        "stepaudio",
    ]

    public static let nonSpeechModelTokens = [
        "tts",
        "cosyvoice",
        "sambert",
        "omni",
        "voice-chat",
        "speech-to-speech",
        "s2s",
        "realtime-preview",
        "-chat",
    ]

    /// Fast ASCII case-insensitive substring check over UTF-8 bytes (zero ICU overhead).
    public static func asciiContains(_ haystack: String, _ needle: String) -> Bool {
        let hUTF8 = haystack.utf8
        let nUTF8 = needle.utf8
        let nCount = nUTF8.count
        guard nCount > 0 else { return true }
        if hUTF8.count < nCount { return false }
        return hUTF8.withContiguousStorageIfAvailable { hBuf in
            nUTF8.withContiguousStorageIfAvailable { nBuf in
                Self.asciiContainsBytes(hBuf, nBuf)
            } ?? Array(nUTF8).withUnsafeBufferPointer { nBuf in
                Self.asciiContainsBytes(hBuf, nBuf)
            }
        } ?? Array(hUTF8).withUnsafeBufferPointer { hBuf in
            Array(nUTF8).withUnsafeBufferPointer { nBuf in
                Self.asciiContainsBytes(hBuf, nBuf)
            }
        }
    }

    private static func asciiContainsBytes(_ h: UnsafeBufferPointer<UInt8>, _ n: UnsafeBufferPointer<UInt8>) -> Bool {
        let hCount = h.count
        let nCount = n.count
        guard hCount >= nCount, nCount > 0 else { return false }
        @inline(__always) func lower(_ b: UInt8) -> UInt8 { (b >= 0x41 && b <= 0x5A) ? (b &+ 32) : b }
        let first = lower(n[0])
        let limit = hCount - nCount
        var i = 0
        while i <= limit {
            if lower(h[i]) == first {
                var j = 1
                while j < nCount && lower(h[i &+ j]) == lower(n[j]) {
                    j &+= 1
                }
                if j == nCount { return true }
            }
            i &+= 1
        }
        return false
    }

    private static func asciiHasPrefix(_ haystack: String, _ prefix: String) -> Bool {
        let hUTF8 = haystack.utf8
        let pUTF8 = prefix.utf8
        guard hUTF8.count >= pUTF8.count else { return false }
        @inline(__always) func lower(_ b: UInt8) -> UInt8 { (b >= 0x41 && b <= 0x5A) ? (b &+ 32) : b }
        var hi = hUTF8.startIndex
        var pi = pUTF8.startIndex
        while pi != pUTF8.endIndex {
            if lower(hUTF8[hi]) != lower(pUTF8[pi]) { return false }
            hi = hUTF8.index(after: hi)
            pi = pUTF8.index(after: pi)
        }
        return true
    }

    /// Reports whether `id` looks like a speech-to-text (ASR) model rather than
    /// a voice-chat, omni, TTS, or text-generation model.
    public static func isLikelySpeechModel(_ id: String) -> Bool {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        for token in nonSpeechModelTokens {
            if asciiContains(trimmed, token) { return false }
        }
        if asciiHasPrefix(trimmed, "qwen-audio-") && !(asciiContains(trimmed, "asr") || asciiContains(trimmed, "transcribe")) {
            return false
        }
        for token in speechModelTokens {
            if asciiContains(trimmed, token) { return true }
        }
        return false
    }

    /// Empirically retired Beijing DashScope ASR snapshots (live probe returned
    /// `"Model not exist."`), mapped to their canonical live replacements for
    /// one-time persisted-settings migration only.
    public static let retiredAliyunSpeechModelReplacements: [String: String] = [
        "qwen3-asr-flash-realtime-2026-02-10": "qwen3-asr-flash-realtime",
        "qwen3-asr-flash-realtime-2025-10-27": "qwen3-asr-flash-realtime",
        "qwen3-asr-flash-2025-09-08": "qwen3-asr-flash",
        "fun-asr-realtime-2025-11-07": "fun-asr-realtime",
        "fun-asr-realtime-2025-09-15": "fun-asr-realtime",
        "paraformer-realtime-v1": "paraformer-realtime-v2",
    ]

    /// Reports whether `id` is supported for live/batch transcription on `providerID`
    /// (filtering out provider-specific batch/file or 8 kHz telephony models that cannot
    /// run over Voxt's 16 kHz WebSocket streaming path).
    public static func isSupportedSpeechModel(_ id: String, forProvider providerID: String) -> Bool {
        guard isLikelySpeechModel(id) else { return false }
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        let canonical = canonicalProviderID(providerID)
        if canonical == "aliyun" || canonical == "dashscope" {
            if asciiContains(trimmed, "-8k-") {
                return false
            }
            if asciiHasPrefix(trimmed, "fun-asr") && !asciiContains(trimmed, "realtime") && !asciiContains(trimmed, "streaming") {
                return false
            }
            if asciiHasPrefix(trimmed, "paraformer") && !asciiContains(trimmed, "realtime") {
                return false
            }
            if asciiHasPrefix(trimmed, "sensevoice") {
                return false
            }
            if asciiHasPrefix(trimmed, "qwen-audio-") && asciiContains(trimmed, "asr") && !asciiContains(trimmed, "streaming") && !asciiContains(trimmed, "realtime") {
                return false
            }
        }
        return true
    }

    /// Reports whether `id` is a pinned dated snapshot (e.g. `qwen3-asr-flash-2025-09-08`
    /// or `qwen3-asr-flash-realtime-20260210`) rather than a canonical alias like
    /// `fun-asr-realtime` or short tag like `glm-asr-2512`.
    public static func isDatedModelSnapshot(_ id: String) -> Bool {
        // Fast zero-allocation UTF-8 scan equivalent to regex: -20\d{2}(?:-\d{2}-\d{2}|\d{4})(?:$|-)
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.utf8.withContiguousStorageIfAvailable { buf -> Bool in
            Self.containsDatedSnapshot(buf)
        } ?? Array(trimmed.utf8).withUnsafeBufferPointer { buf -> Bool in
            Self.containsDatedSnapshot(buf)
        }
    }

    private static func containsDatedSnapshot(_ buf: UnsafeBufferPointer<UInt8>) -> Bool {
        let count = buf.count
        guard count >= 9 else { return false }
        @inline(__always) func isDigit(_ b: UInt8) -> Bool { b >= 0x30 && b <= 0x39 }
        let dash: UInt8 = 0x2D // '-'
        let two: UInt8 = 0x32  // '2'
        let zero: UInt8 = 0x30 // '0'
        var i = 0
        let limit = count - 9
        while i <= limit {
            if buf[i] == dash && buf[i + 1] == two && buf[i + 2] == zero
                && isDigit(buf[i + 3]) && isDigit(buf[i + 4]) {
                if i + 11 <= count
                    && buf[i + 5] == dash
                    && isDigit(buf[i + 6]) && isDigit(buf[i + 7])
                    && buf[i + 8] == dash
                    && isDigit(buf[i + 9]) && isDigit(buf[i + 10])
                    && (i + 11 == count || buf[i + 11] == dash) {
                    return true
                }
                if isDigit(buf[i + 5]) && isDigit(buf[i + 6])
                    && isDigit(buf[i + 7]) && isDigit(buf[i + 8])
                    && (i + 9 == count || buf[i + 9] == dash) {
                    return true
                }
            }
            i += 1
        }
        return false
    }

    /// Deduplicates `models` while preserving relative order, placing `defaultModel`
    /// (if present) first, then canonical non-dated aliases, then dated snapshots last.
    public static func prioritizeCanonicalModels(_ models: [String], defaultModel: String? = nil) -> [String] {
        var seen = Set<String>()
        var unique: [String] = []
        for raw in models {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { continue }
            unique.append(trimmed)
        }
        let trimmedDefault = defaultModel?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var head: [String] = []
        var canonical: [String] = []
        var dated: [String] = []
        for id in unique {
            if !trimmedDefault.isEmpty && id == trimmedDefault {
                head.append(id)
            } else if isDatedModelSnapshot(id) {
                dated.append(id)
            } else {
                canonical.append(id)
            }
        }
        return head + canonical + dated
    }

    private static func canonicalProviderID(_ raw: String) -> String {
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let dash = lower.lastIndex(of: "-"),
           dash < lower.index(before: lower.endIndex),
           lower[lower.index(after: dash)...].allSatisfy(\.isNumber) {
            return String(lower[..<dash])
        }
        return lower
    }
}
