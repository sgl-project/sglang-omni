import Foundation
import KotoSessionKit
import SwiftUI
import Testing
@testable import VoxtDesign
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct Build126PerfBucketATests {
    private final class FakeCore: CoreService, @unchecked Sendable {
        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            ProcessResult(text: request.text, latencyMillis: 1)
        }

        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "ok", latencyMillis: 1)
        }

        func testProvider(_ provider: CoreProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }

        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }

        func presets() async throws -> [Preset] { [] }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }

        func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
            MeetingSummaryStartResult(jobID: "perf-job")
        }

        func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
            MeetingSummaryPollResult(
                seq: 1,
                done: true,
                result: MeetingSummaryResult(title: "Summary", body: "Body", takeaways: [], todos: [], latencyMillis: 1)
            )
        }

        func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
            MeetingSummaryCancelResult(cancelled: true)
        }

        func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult {
            MeetingFollowUpResult(answer: "ok", model: "fake", latencyMillis: 1)
        }
    }

    @MainActor
    private func makeModel() -> (AppModel, URL, String) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b126-perf-\(UUID().uuidString)")
        let suite = "voxt.b126.perf.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore([:]),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        VoxtSystemIntentBridge.shared.register(model)
        return (model, dir, suite)
    }

    @MainActor
    private func tearDown(_ dir: URL, suite: String, model: AppModel? = nil) {
        model?.session.cancel()
        VoxtSystemIntentBridge.shared.resetForTesting()
        UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test @MainActor
    func summaryCountZeroCacheHitAvoidsSQLiteFallback() throws {
        let (model, dir, suite) = makeModel()
        defer { tearDown(dir, suite: suite, model: model) }

        let eZero = HistoryEntry(feature: .transcribe, speech: "zero", result: "zero", title: "Zero", seconds: 5)
        let eOne = HistoryEntry(feature: .transcribe, speech: "one", result: "one", title: "One", seconds: 5)
        _ = try model.historyStore.add(eZero)
        _ = try model.historyStore.add(eOne)

        var summary = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [eOne.id],
            seconds: 5,
            summary: KotoMeetingSummary(title: "S1", body: "Body")
        )
        summary.summary.recordVersion(title: "S1", body: "Body", takeaways: [], todos: [], templateID: "default", modelLabel: "fake", instruction: "")
        try model.historyStore.saveArtifact(summary)

        model.reloadHistory()
        let before = model.summaryCountFallbackQueryCount

        // Both entries are loaded into the current page: zero count must hit cache without SQLite fallback.
        #expect(model.summaryCount(forRecordingID: eZero.id) == 0)
        #expect(model.summaryCount(forRecordingID: eOne.id) == 1)
        #expect(model.summaryCountFallbackQueryCount == before)

        // Adding a summary for eZero and refreshing must immediately update the cached count to 1.
        var summary2 = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [eZero.id],
            seconds: 5,
            summary: KotoMeetingSummary(title: "S2", body: "Body")
        )
        summary2.summary.recordVersion(title: "S2", body: "Body", takeaways: [], todos: [], templateID: "default", modelLabel: "fake", instruction: "")
        try model.historyStore.saveArtifact(summary2)
        model.reloadHistory()
        #expect(model.summaryCount(forRecordingID: eZero.id) == 1)
        #expect(model.summaryCountFallbackQueryCount == before)

        // Unloaded recording ID still falls back cleanly to SQLite.
        let unloadedID = UUID()
        #expect(model.summaryCount(forRecordingID: unloadedID) == 0)
        #expect(model.summaryCountFallbackQueryCount == before + 1)
    }

    @Test
    func exportWAVCacheReusesUnchangedFileAndInvalidatesOnChange() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-wav-cache-\(UUID().uuidString)")
        let exportDir = dir.appendingPathComponent("exports")
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = TakeStore(directory: dir.appendingPathComponent("takes"))
        let take = try store.begin(feature: .transcribe, source: "")
        let chunk1 = Data(repeating: 0x11, count: 3200)
        try store.appendPCM16(chunk1, to: take.id)
        try store.mark(take.id, .failed, feature: .transcribe, source: "", turns: [])

        let url1 = try store.exportWAV(take.id, to: exportDir)
        let attrs1 = try FileManager.default.attributesOfItem(atPath: url1.path)
        let inode1 = attrs1[.systemFileNumber] as? NSNumber
        let size1 = attrs1[.size] as? NSNumber
        #expect(size1?.intValue == 44 + chunk1.count)

        let url2 = try store.exportWAV(take.id, to: exportDir)
        let attrs2 = try FileManager.default.attributesOfItem(atPath: url2.path)
        let inode2 = attrs2[.systemFileNumber] as? NSNumber
        #expect(url1 == url2)
        #expect(inode1 != nil && inode1 == inode2, "Unchanged finalized take must reuse cached WAV without rewriting")

        // Mutate underlying PCM and verify regeneration picks up the new byte length.
        let chunk2 = Data(repeating: 0x22, count: 1600)
        try store.appendPCM16(chunk2, to: take.id)
        let url3 = try store.exportWAV(take.id, to: exportDir)
        let attrs3 = try FileManager.default.attributesOfItem(atPath: url3.path)
        let size3 = attrs3[.size] as? NSNumber
        #expect(size3?.intValue == 44 + chunk1.count + chunk2.count)
    }

    @Test
    func voxtSiriWaveRibbonPathsBitForBitIdenticalAndValid() {
        let rect = CGRect(x: 0, y: 0, width: 180, height: 36)
        let steps = 72
        let twoPi = Double.pi * 2.0
        let freqs = VoxtSiriWave.filamentFrequencies
        let speeds = VoxtSiriWave.filamentSpeeds
        let phaseOffsets: [Double] = [0.0, 1.8, 3.3]
        let ampScales: [Double] = [0.70, 0.88, 1.00]
        let elapsed = 0.42
        let active = 0.65

        for idx in 0..<freqs.count {
            let paths = VoxtSiriWave.ribbonPaths(in: rect, layerIndex: idx, elapsed: elapsed, active: active)
            #expect(!paths.stroke.isEmpty)
            #expect(!paths.fill.isEmpty)

            // Reference formula check.
            let baseAmp = Double(rect.height) * 0.38 * (0.20 + 0.80 * active)
            let amp = baseAmp * ampScales[idx]
            var refTop = Path()
            for i in 0...steps {
                let u = Double(i) / Double(steps)
                let x = rect.minX + CGFloat(u) * rect.width
                let env = pow(sin(Double.pi * u), VoxtSiriWave.envelopeFalloff)
                let packet = 0.72 + 0.28 * sin(u * twoPi * 0.85 - elapsed * 2.6 + phaseOffsets[idx])
                let yOff = env * packet * amp * sin(u * twoPi * freqs[idx] - elapsed * speeds[idx] + phaseOffsets[idx])
                let pt = CGPoint(x: x, y: rect.midY + CGFloat(yOff))
                if i == 0 { refTop.move(to: pt) } else { refTop.addLine(to: pt) }
            }
            #expect(paths.stroke.description == refTop.description)
        }
    }

    @Test @MainActor
    func systemIntentBridgeBatchSummaryCountsMatchPerRecordingCounts() throws {
        let (model, dir, suite) = makeModel()
        defer { tearDown(dir, suite: suite, model: model) }

        let r0 = HistoryEntry(feature: .transcribe, speech: "alpha", result: "alpha", title: "Alpha", seconds: 10)
        let r1 = HistoryEntry(feature: .transcribe, speech: "beta", result: "beta", title: "Beta", seconds: 12)
        let r2 = HistoryEntry(feature: .transcribe, speech: "gamma", result: "gamma", title: "Gamma", seconds: 15)
        _ = try model.historyStore.add(r0)
        _ = try model.historyStore.add(r1)
        _ = try model.historyStore.add(r2)

        var a1 = HistoryArtifact(kind: .summary, sourceRecordingIDs: [r1.id, r2.id], seconds: 27, summary: KotoMeetingSummary(title: "S1", body: "B1"))
        a1.summary.recordVersion(title: "S1", body: "B1", takeaways: [], todos: [], templateID: "default", modelLabel: "fake", instruction: "")
        var a2 = HistoryArtifact(kind: .summary, sourceRecordingIDs: [r2.id], seconds: 15, summary: KotoMeetingSummary(title: "S2", body: "B2"))
        a2.summary.recordVersion(title: "S2", body: "B2", takeaways: [], todos: [], templateID: "default", modelLabel: "fake", instruction: "")
        try model.historyStore.saveArtifact(a1)
        try model.historyStore.saveArtifact(a2)

        let bridge = VoxtSystemIntentBridge.shared
        let expected: [UUID: Int] = [r0.id: 0, r1.id: 1, r2.id: 2]

        for snap in bridge.recentRecordings(limit: 10) {
            #expect(snap.summaryCount == expected[snap.id])
        }
        for snap in bridge.recordings(ids: [r0.id, r1.id, r2.id]) {
            #expect(snap.summaryCount == expected[snap.id])
        }
        for snap in bridge.searchRecordings(query: "gamma", limit: 10) {
            #expect(snap.summaryCount == 2)
        }
        for snap in try bridge.recordingsForSummary(id: a1.id) {
            #expect(snap.summaryCount == expected[snap.id])
        }

        // Structural guard: VoxtSystemIntentBridge must batch counts via artifactCounts(forRecordingIDs:).
        let bridgeURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI/VoxtSystemIntentBridge.swift")
        let bridgeSrc = try String(contentsOf: bridgeURL, encoding: .utf8)
        #expect(bridgeSrc.contains("artifactCounts(forRecordingIDs:"))
        #expect(!bridgeSrc.contains("artifacts(forRecordingID: entry.id, kind: .summary).count"))
    }
}
