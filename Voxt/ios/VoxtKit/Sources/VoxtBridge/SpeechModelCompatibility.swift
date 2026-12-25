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

    /// Reports whether `id` looks like a speech-to-text (ASR) model rather than
    /// a voice-chat, omni, TTS, or text-generation model.
    public static func isLikelySpeechModel(_ id: String) -> Bool {
        let lower = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !lower.isEmpty else { return false }
        if nonSpeechModelTokens.contains(where: { lower.contains($0) }) {
            return false
        }
        if lower.hasPrefix("qwen-audio-") && !(lower.contains("asr") || lower.contains("transcribe")) {
            return false
        }
        return speechModelTokens.contains(where: { lower.contains($0) })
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
        let lower = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let canonical = canonicalProviderID(providerID)
        if canonical == "aliyun" || canonical == "dashscope" {
            if lower.contains("-8k-") {
                return false
            }
            if lower.hasPrefix("fun-asr") && !lower.contains("realtime") && !lower.contains("streaming") {
                return false
            }
            if lower.hasPrefix("paraformer") && !lower.contains("realtime") {
                return false
            }
            if lower.hasPrefix("sensevoice") {
                return false
            }
            if lower.hasPrefix("qwen-audio-") && lower.contains("asr") && !lower.contains("streaming") && !lower.contains("realtime") {
                return false
            }
        }
        return true
    }

    /// Reports whether `id` is a pinned dated snapshot (e.g. `qwen3-asr-flash-2025-09-08`
    /// or `qwen3-asr-flash-realtime-20260210`) rather than a canonical alias like
    /// `fun-asr-realtime` or short tag like `glm-asr-2512`.
    public static func isDatedModelSnapshot(_ id: String) -> Bool {
        let lower = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let pattern = #"-20\d{2}(?:-\d{2}-\d{2}|\d{4})(?:$|-)"#
        return lower.range(of: pattern, options: .regularExpression) != nil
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
