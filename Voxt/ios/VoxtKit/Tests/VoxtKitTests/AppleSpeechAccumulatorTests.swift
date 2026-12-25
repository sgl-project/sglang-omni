import Foundation
import Testing
@testable import VoxtKit

@Suite("Apple Speech Mid-Utterance Accumulator")
struct AppleSpeechAccumulatorTests {
    @Test func incrementalPartialGrowthDoesNotDuplicate() {
        var acc = AppleSpeechTranscriptAccumulator(language: "zh")
        #expect(acc.ingest(text: "我", startTime: 0.2, endTime: 0.5) == "我")
        #expect(acc.ingest(text: "我觉得", startTime: 0.2, endTime: 0.9) == "我觉得")
        #expect(acc.ingest(text: "我觉得今天很好", startTime: 0.2, endTime: 1.6) == "我觉得今天很好")
        #expect(acc.committedParts.isEmpty)
    }

    @Test func shortSelfCorrectionReplacesActiveHypothesis() {
        var acc = AppleSpeechTranscriptAccumulator(language: "zh")
        #expect(acc.ingest(text: "我看看", startTime: 0.2, endTime: 0.8) == "我看看")
        #expect(acc.ingest(text: "我来看看", startTime: 0.2, endTime: 1.1) == "我来看看")
        #expect(acc.ingest(text: "看一下", startTime: 0.2, endTime: 0.9) == "看一下")
        #expect(acc.ingest(text: "看以下", startTime: 0.2, endTime: 0.9) == "看以下")
        #expect(acc.committedParts.isEmpty)
    }

    @Test func timestampJumpCommitsPrePauseClause() {
        var acc = AppleSpeechTranscriptAccumulator(language: "zh")
        #expect(acc.ingest(
            text: "我觉得今天下午的会议我们可以先讨论这个方案",
            startTime: 0.5,
            endTime: 4.2
        ) == "我觉得今天下午的会议我们可以先讨论这个方案")

        let afterPause = acc.ingest(
            text: "然后明天再确认",
            startTime: 5.75,
            endTime: 7.5
        )
        #expect(afterPause == "我觉得今天下午的会议我们可以先讨论这个方案然后明天再确认")
        #expect(acc.committedParts == ["我觉得今天下午的会议我们可以先讨论这个方案"])
    }

    @Test func englishTimestampJumpJoinsWithSpace() {
        var acc = AppleSpeechTranscriptAccumulator(language: "en")
        _ = acc.ingest(
            text: "We should finalize the draft today",
            startTime: 0.3,
            endTime: 3.1
        )
        let afterPause = acc.ingest(
            text: "and ship tomorrow morning",
            startTime: 4.6,
            endTime: 6.4
        )
        #expect(afterPause == "We should finalize the draft today and ship tomorrow morning")
    }

    @Test func zeroTimestampDisjointShortDropCommitsPreviousClause() {
        var acc = AppleSpeechTranscriptAccumulator(language: "zh")
        _ = acc.ingest(text: "我觉得今天下午的会议可以先讨论方案", startTime: 0, endTime: 0)
        #expect(acc.ingest(text: "然后", startTime: 0, endTime: 0) == "我觉得今天下午的会议可以先讨论方案然后")
        #expect(acc.ingest(text: "然后明天定下来", startTime: 0, endTime: 0) == "我觉得今天下午的会议可以先讨论方案然后明天定下来")
        #expect(acc.committedParts.count == 1)
    }

    @Test func restoringFullPrefixDeduplicatesCommittedClause() {
        var acc = AppleSpeechTranscriptAccumulator(language: "zh")
        _ = acc.ingest(text: "我觉得今天下午的会议可以先讨论方案", startTime: 0, endTime: 0)
        _ = acc.ingest(text: "然后", startTime: 0, endTime: 0)
        let restored = acc.ingest(text: "我觉得今天下午的会议可以先讨论方案然后明天定下来", startTime: 0, endTime: 0)
        #expect(restored == "我觉得今天下午的会议可以先讨论方案然后明天定下来")
        #expect(acc.committedParts.isEmpty)
    }

    @Test func spontaneousFinalCommitPreservesClauseAndResetsActiveState() {
        var acc = AppleSpeechTranscriptAccumulator(language: "zh")
        _ = acc.ingest(text: "其实这种这么基础的问题", startTime: 0.2, endTime: 2.5)
        let committed = acc.commitActiveAndReset()
        #expect(committed == "其实这种这么基础的问题")
        #expect(acc.activeText.isEmpty)
        #expect(acc.committedParts.isEmpty)
    }
}
