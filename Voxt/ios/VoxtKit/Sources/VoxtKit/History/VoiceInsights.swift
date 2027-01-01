import Foundation

/// Aggregated, 100%-real speaking insights derived from the user's `HistoryEntry` log.
/// Never invents or pads numbers; environment counts only increment when real acoustic
/// telemetry (`noiseFloorDB`, `speechLevelDB`) was measured during capture.
public struct VoiceInsights: Equatable, Sendable {
    public let totalSessions: Int
    public let totalWordsOrChars: Int
    public let totalSeconds: Double
    public let longestSeconds: Double
    public let noisyRescues: Int
    public let whisperSessions: Int
    public let estimatedMinutesSaved: Int
    public let speedMultiplier: Double?

    public static let shareWebsiteURL = URL(string: "https://voxt-mobile.jingtao.io")!
    public static let shareWebsiteDisplay = "voxt-mobile.jingtao.io"

    public static func summarize(_ entries: [HistoryEntry]) -> VoiceInsights {
        var totalUnits = 0
        var totalSeconds = 0.0
        var longestSeconds = 0.0
        var noisyRescues = 0
        var whisperSessions = 0

        for entry in entries {
            let text = entry.result.trimmingCharacters(in: .whitespacesAndNewlines)
            totalUnits += countUnits(text)
            let secs = max(0, entry.seconds)
            totalSeconds += secs
            if secs > longestSeconds {
                longestSeconds = secs
            }
            if let floor = entry.noiseFloorDB, floor > -45.0 {
                noisyRescues += 1
            } else if let speech = entry.speechLevelDB, speech < -36.0, (entry.noiseFloorDB ?? -60.0) < -50.0 {
                whisperSessions += 1
            }
        }

        // Conservative mobile thumb typing baseline: ~38 words/CJK chars per minute.
        let typingMinutes = Double(totalUnits) / 38.0
        let speakingMinutes = totalSeconds / 60.0
        let savedMinutes = max(0, Int((typingMinutes - speakingMinutes).rounded()))

        let multiplier: Double?
        if totalSeconds >= 10, totalUnits >= 15 {
            let spokenPerMin = Double(totalUnits) / (totalSeconds / 60.0)
            let raw = spokenPerMin / 38.0
            if raw >= 1.2 {
                multiplier = min(6.0, (raw * 10.0).rounded() / 10.0)
            } else {
                multiplier = nil
            }
        } else {
            multiplier = nil
        }

        return VoiceInsights(
            totalSessions: entries.count,
            totalWordsOrChars: totalUnits,
            totalSeconds: totalSeconds,
            longestSeconds: longestSeconds,
            noisyRescues: noisyRescues,
            whisperSessions: whisperSessions,
            estimatedMinutesSaved: savedMinutes,
            speedMultiplier: multiplier
        )
    }

    /// Counts CJK ideographs individually and contiguous Latin/numeric words as 1 unit each.
    public static func countUnits(_ text: String) -> Int {
        var units = 0
        var inLatinWord = false
        for scalar in text.unicodeScalars {
            if (0x4E00...0x9FFF).contains(scalar.value) || (0x3400...0x4DBF).contains(scalar.value) {
                if inLatinWord {
                    units += 1
                    inLatinWord = false
                }
                units += 1
            } else if CharacterSet.alphanumerics.contains(scalar) {
                inLatinWord = true
            } else if inLatinWord {
                units += 1
                inLatinWord = false
            }
        }
        if inLatinWord {
            units += 1
        }
        return units
    }
}
