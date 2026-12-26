import Foundation
import Testing
@testable import VoxtKit

@Suite struct VoiceInsightsTests {
    @Test func summarizesRealDurationWordsNoisyRescuesAndWhispers() {
        let entries = [
            HistoryEntry(
                feature: .transcribe,
                speech: "raw 1",
                result: "今天在商场测试了一下 Voxt 的语音输入效果非常清楚",
                seconds: 8.0,
                noiseFloorDB: -38.0,
                speechLevelDB: -22.0
            ),
            HistoryEntry(
                feature: .transcribe,
                speech: "raw 2",
                result: "深夜轻声说了一句测试话看看能不能识别出来",
                seconds: 6.0,
                noiseFloorDB: -64.0,
                speechLevelDB: -42.0
            ),
            HistoryEntry(
                feature: .transcribe,
                speech: "raw 3",
                result: "Hello world this is a long continuous dictation test with multiple English words",
                seconds: 22.0,
                noiseFloorDB: -56.0,
                speechLevelDB: -28.0
            ),
        ]

        let summary = VoiceInsights.summarize(entries)
        #expect(summary.totalSessions == 3)
        #expect(summary.totalWordsOrChars == VoiceInsights.countUnits(entries[0].result) + VoiceInsights.countUnits(entries[1].result) + VoiceInsights.countUnits(entries[2].result))
        #expect(summary.totalSeconds == 36.0)
        #expect(summary.longestSeconds == 22.0)
        #expect(summary.noisyRescues == 1)
        #expect(summary.whisperSessions == 1)
        #expect(summary.speedMultiplier != nil)
    }

    @Test func emptyHistoryProducesZeroRealCounts() {
        let summary = VoiceInsights.summarize([])
        #expect(summary.totalSessions == 0)
        #expect(summary.totalWordsOrChars == 0)
        #expect(summary.noisyRescues == 0)
        #expect(summary.whisperSessions == 0)
        #expect(summary.speedMultiplier == nil)
    }
}
