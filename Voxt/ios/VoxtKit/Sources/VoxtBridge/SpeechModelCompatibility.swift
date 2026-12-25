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
        }
        return true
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
