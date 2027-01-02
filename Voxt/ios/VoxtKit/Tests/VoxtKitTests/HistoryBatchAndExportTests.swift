import Foundation
import KotoSessionKit
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@MainActor
@Suite struct HistoryBatchAndExportTests {
    private func sampleEntries() -> [HistoryEntry] {
        [
            HistoryEntry(
                id: UUID(uuidString: "11111111-1111-1111-1111-111111111111")!,
                date: Date(timeIntervalSince1970: 1_765_600_000),
                feature: .transcribe,
                speech: "um hello, \"world\"\nline two",
                result: "Hello, \"world\"\nline two.",
                title: "Greeting",
                seconds: 3.4
            ),
            HistoryEntry(
                id: UUID(uuidString: "22222222-2222-2222-2222-222222222222")!,
                date: Date(timeIntervalSince1970: 1_765_600_120),
                feature: .translate,
                speech: "明天下午三点开会",
                result: "Let's meet tomorrow at 3 PM.",
                title: "",
                seconds: 2.1
            ),
        ]
    }

    @Test func combinedCopyJoinsCleanedResultsWithBlankLines() {
        let entries = sampleEntries()
        let text = HistoryExporter.combinedCopyText(entries: entries)
        #expect(text == "Hello, \"world\"\nline two.\n\nLet's meet tomorrow at 3 PM.")
    }

    @Test func markdownAndPlainTextHonorInjectedLocalizedLabelsAndContentFlags() {
        let entries = sampleEntries()
        let labels = HistoryExportLabels(cleaned: "整理后文本", rawTranscript: "原始转录", audio: "音频文件")
        let audioMap = [entries[0].id: "01-test.wav"]

        let mdBoth = HistoryExporter.renderText(
            entries: entries,
            options: HistoryExportOptions(includeCleaned: true, includeRawTranscript: true, includeAudio: true, format: .markdown),
            audioFileNames: audioMap,
            labels: labels
        )
        #expect(mdBoth.contains("### 整理后文本"))
        #expect(mdBoth.contains("### 原始转录"))
        #expect(mdBoth.contains("音频文件: `01-test.wav`"))
        #expect(mdBoth.contains("um hello"))
        #expect(mdBoth.contains("Let's meet tomorrow at 3 PM."))

        let txtRawOnly = HistoryExporter.renderText(
            entries: entries,
            options: HistoryExportOptions(includeCleaned: false, includeRawTranscript: true, includeAudio: false, format: .plainText),
            labels: labels
        )
        #expect(txtRawOnly.contains("明天下午三点开会"))
        #expect(!txtRawOnly.contains("Let's meet tomorrow at 3 PM."))
        #expect(!txtRawOnly.contains("[整理后文本]"))
    }

    @Test func jsonAndCsvExportProduceValidEscapedData() throws {
        let entries = sampleEntries()
        let audioMap = [entries[0].id: "01-test.wav"]

        let jsonStr = HistoryExporter.renderText(
            entries: entries,
            options: HistoryExportOptions(includeCleaned: true, includeRawTranscript: true, includeAudio: true, format: .json),
            audioFileNames: audioMap
        )
        let parsed = try JSONSerialization.jsonObject(with: Data(jsonStr.utf8)) as? [[String: Any]]
        #expect(parsed?.count == 2)
        #expect(parsed?[0]["cleaned"] as? String == "Hello, \"world\"\nline two.")
        #expect(parsed?[0]["rawTranscript"] as? String == "um hello, \"world\"\nline two")
        #expect(parsed?[0]["audioFile"] as? String == "01-test.wav")
        #expect(parsed?[1]["audioFile"] == nil)

        let csvStr = HistoryExporter.renderText(
            entries: entries,
            options: HistoryExportOptions(includeCleaned: true, includeRawTranscript: true, includeAudio: true, format: .csv),
            audioFileNames: audioMap
        )
        #expect(csvStr.hasPrefix("\u{FEFF}date,feature,seconds,title,cleaned,raw_transcript,audio_file\r\n"))
        #expect(csvStr.contains("\"Hello, \"\"world\"\"\nline two.\""))
        #expect(csvStr.contains("01-test.wav"))
    }

    @Test func exportWritesTextAndCopiedAudioFilesToBundle() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("export-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let fakeWav = tmp.appendingPathComponent("src.wav")
        try Data("RIFF0000WAVE".utf8).write(to: fakeWav)

        let entries = sampleEntries()
        let bundle = try HistoryExporter.export(
            entries: entries,
            options: HistoryExportOptions(includeCleaned: true, includeRawTranscript: false, includeAudio: true, format: .markdown),
            rootDirectory: tmp.appendingPathComponent("out"),
            audioURLFor: { $0.id == entries[0].id ? fakeWav : nil }
        )

        #expect(bundle.textFileURL != nil)
        #expect(bundle.audioFileURLs.count == 1)
        #expect(bundle.fileURLs.count == 2)
        #expect(FileManager.default.fileExists(atPath: bundle.textFileURL!.path))
        #expect(FileManager.default.fileExists(atPath: bundle.audioFileURLs[0].path))

        // Audio-only export produces zero text file and only WAVs.
        let audioOnly = try HistoryExporter.export(
            entries: entries,
            options: HistoryExportOptions(includeCleaned: false, includeRawTranscript: false, includeAudio: true, format: .markdown),
            rootDirectory: tmp.appendingPathComponent("out-audio"),
            audioURLFor: { $0.id == entries[0].id ? fakeWav : nil }
        )
        #expect(audioOnly.textFileURL == nil)
        #expect(audioOnly.audioFileURLs.count == 1)
    }

    @Test func batchReprocessAndRetranscribeUpdateHistoryAndSkipMissingAudio() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = FakeCore()
        core.answer = ProcessResult(text: "Refined output", latencyMillis: 1)
        let keys = MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"])
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            microphoneAllowed: { true }
        )

        // Seed 2 history entries directly into the store (neither has archived audio).
        let store = HistoryStore(directory: dir)
        let e1 = HistoryEntry(feature: .transcribe, speech: "raw one", result: "old one")
        let e2 = HistoryEntry(feature: .transcribe, speech: "raw two", result: "old two")
        try store.add(e1)
        try store.add(e2)
        model.reloadHistory()
        #expect(model.history.count == 2)

        var progressSteps: [(Int, Int)] = []
        let reprocessRes = await model.batchReprocessHistoryText(model.history) { cur, tot in
            progressSteps.append((cur, tot))
        }
        #expect(reprocessRes.succeeded == 2 && reprocessRes.failed == 0 && reprocessRes.skipped == 0)
        #expect(progressSteps.count == 2 && progressSteps.last?.0 == 2 && progressSteps.last?.1 == 2)
        #expect(model.history.allSatisfy { $0.result == "Refined output" })

        // Re-transcribe skips entries that have no saved audio gracefully.
        let retranscribeRes = await model.batchRetranscribeHistory(model.history)
        #expect(retranscribeRes.succeeded == 0 && retranscribeRes.skipped == 2 && retranscribeRes.failed == 0)
    }

    @Test func pendingKeyboardHistoryIngestsEntryAndArchivedAudioIntoHistory() async throws {
        let dir = scratchDirectory()
        let sharedDir = scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: sharedDir)
        }

        let channel = DictationChannel(directory: sharedDir, name: "test.kb.history.\(UUID().uuidString)")
        let pcm = Data(repeating: 0x12, count: 16_000 * 2) // 1.0s @ 16 kHz PCM16
        let queued = PendingKeyboardHistoryItem(
            date: Date(timeIntervalSince1970: 1_797_180_000),
            feature: .transcribe,
            speech: "um hello keyboard",
            result: "Hello keyboard.",
            seconds: 1.0
        )
        channel.appendPendingHistory(queued, pcm16: pcm)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )

        #expect(model.history.count == 1)
        let imported = try #require(model.history.first)
        #expect(imported.id == queued.id)
        #expect(imported.speech == "um hello keyboard")
        #expect(imported.result == "Hello keyboard.")
        #expect(imported.seconds == 1.0)
        #expect(model.hasAudio(for: imported))

        // Queue must be drained so re-ingesting never duplicates.
        model.ingestPendingKeyboardHistory()
        #expect(model.history.count == 1)

        // Failed keyboard recording must be preserved as an unsent Take with exact error reason.
        let failed = PendingKeyboardHistoryItem(
            date: Date(timeIntervalSince1970: 1_797_180_100),
            feature: .transcribe,
            speech: "",
            result: "",
            warning: "The network connection was lost.",
            seconds: 1.0,
            failedError: "The network connection was lost."
        )
        channel.appendPendingHistory(failed, pcm16: pcm)
        model.ingestPendingKeyboardHistory()
        #expect(model.unsent.count == 1)
        #expect(model.unsent.first?.status == .failed)
        if case .other(let msg)? = model.unsent.first?.problem {
            #expect(msg == "The network connection was lost.")
        } else {
            Issue.record("Expected failed take to carry exact failure reason")
        }
    }

    @Test func clearAllHistoryRemovesBothTranscriptsAndUnsentTakes() async throws {
        let dir = scratchDirectory()
        let sharedDir = scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: sharedDir)
        }

        let channel = DictationChannel(directory: sharedDir, name: "test.clear.all.\(UUID().uuidString)")
        let pcm = Data(repeating: 0x05, count: 16_000 * 2)
        channel.appendPendingHistory(
            PendingKeyboardHistoryItem(
                feature: .transcribe,
                speech: "hello",
                result: "Hello.",
                seconds: 1.0
            ),
            pcm16: pcm
        )
        channel.appendPendingHistory(
            PendingKeyboardHistoryItem(
                feature: .transcribe,
                speech: "",
                result: "",
                warning: "No speech was heard.",
                seconds: 0.4,
                failedError: "No speech was heard."
            ),
            pcm16: pcm
        )

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )

        #expect(model.history.count == 1)
        #expect(model.unsent.count == 1)

        model.clearAllHistory()
        #expect(model.history.isEmpty)
        #expect(model.unsent.isEmpty)
    }

    @Test func pendingKeyboardHistoryPreservesSpeechAndLLMModelsWithLegacyFallback() async throws {
        // Legacy JSON omitting speechModel / llmModel must decode cleanly as nil.
        let legacyJSON = """
        {
          "id": "33333333-3333-3333-3333-333333333333",
          "date": 0,
          "feature": "transcribe",
          "speech": "hi",
          "result": "Hi",
          "warning": "",
          "seconds": 1.2
        }
        """.data(using: .utf8)!
        let decodedLegacy = try JSONDecoder().decode(PendingKeyboardHistoryItem.self, from: legacyJSON)
        #expect(decodedLegacy.speechModel == nil)
        #expect(decodedLegacy.llmModel == nil)

        let dir = scratchDirectory()
        let sharedDir = scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: sharedDir)
        }
        let channel = DictationChannel(directory: sharedDir, name: "test.kb.models.\(UUID().uuidString)")
        let queued = PendingKeyboardHistoryItem(
            date: Date(timeIntervalSince1970: 1_797_180_200),
            feature: .transcribe,
            speech: "hello world",
            result: "Hello world",
            seconds: 2.0,
            totalMs: 1400,
            asrMs: 900,
            llmMs: 500,
            speechProvider: "openai",
            llmProvider: "openai",
            speechModel: "gpt-4o-mini-transcribe",
            llmModel: "gpt-5.4-mini"
        )
        channel.appendPendingHistory(queued)
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )
        let imported = try #require(model.history.first)
        #expect(imported.metrics?.speechEngine == "gpt-4o-mini-transcribe")
        #expect(imported.metrics?.llmModel == "gpt-5.4-mini")
        #expect(imported.metrics?.path == "keyboard_direct")
    }

    @Test func batchRetranscribeSelectionProcessesSelectedUnsentTakesIntoHistory() async throws {
        let dir = scratchDirectory()
        let channel = DictationChannel(
            directory: dir.appendingPathComponent("Dictation", isDirectory: true),
            name: "test.batch.unsent.\(UUID().uuidString)"
        )
        let pcm = Data(repeating: 0x10, count: 16_000 * 2)
        channel.appendPendingHistory(
            PendingKeyboardHistoryItem(
                id: UUID(),
                date: Date(),
                feature: .transcribe,
                speech: "",
                result: "",
                seconds: 1.0,
                failedError: "Cancelled"
            ),
            pcm16: pcm
        )

        let core = FakeCore()
        core.speechText = "Recovered speech"
        core.answer = ProcessResult(text: "Recovered speech.", latencyMillis: 1)
        let keys = MemoryKeyStore([
            KeyAccount.speech("openai"): "test-key",
            KeyAccount.languageModel("openai"): "test-key",
        ])
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        model.settings.languageModel.preset = "openai"

        #expect(model.unsent.count == 1)
        #expect(model.hasAudio(for: model.unsent[0]))

        let summary = await model.batchRetranscribeSelection(entries: [], unsentTakes: model.unsent)
        #expect(summary.total == 1)
        #expect(summary.succeeded == 1)
        #expect(summary.failed == 0)
        #expect(model.unsent.isEmpty)
        #expect(model.history.contains { $0.result == "Recovered speech." })
    }

    @Test func historyStorePersistsPerformanceMetricsAndFormatsSummaryPill() throws {
        let dir = scratchDirectory()
        let store = HistoryStore(directory: dir)
        let metrics = HistoryPerformanceMetrics(
            totalMs: 3_720,
            dspMs: 140,
            asrMs: 1_120,
            llmMs: 2_460,
            speechEngine: "Qwen3-ASR 1.7B (ANE)",
            llmProvider: "openai",
            path: "stream",
            headStart: "hit",
            tokPerSec: 22.8,
            rtf: 0.16,
            ttftMs: 390,
            chunks: 4
        )
        let entry = HistoryEntry(
            feature: .transcribe,
            speech: "raw text",
            result: "Clean text.",
            seconds: 12.5,
            metrics: metrics
        )
        try store.add(entry)

        // Re-open fresh HistoryStore against the same SQLite DB to verify persistence.
        let reopened = HistoryStore(directory: dir)
        let loaded = try #require(reopened.entries().first)
        #expect(loaded.id == entry.id)
        #expect(loaded.metrics == metrics)

        // Formatting check (English & Chinese).
        #expect(HistoryPerformanceFormatter.formatDuration(ms: 140) == "140ms")
        #expect(HistoryPerformanceFormatter.formatDuration(ms: 1_120) == "1.1s")
        #expect(HistoryPerformanceFormatter.inlinePill(for: metrics, totalPrefix: "Total") == "Total 3.7s  ASR 1.1s  LLM 2.5s")
        #expect(HistoryPerformanceFormatter.inlinePill(for: metrics, totalPrefix: "总耗时") == "总耗时 3.7s  ASR 1.1s  LLM 2.5s")
    }

    @Test func historyStorePersistsLLMModelAndDecodesLegacyJSONWithoutIt() throws {
        let dir = scratchDirectory()
        let store = HistoryStore(directory: dir)
        let metrics = HistoryPerformanceMetrics(
            totalMs: 10_000,
            dspMs: 518,
            asrMs: 553,
            llmMs: 8_929,
            speechEngine: "Qwen3-ASR 0.6B",
            llmProvider: "openai",
            llmModel: "gpt-5.4-mini",
            path: "stream"
        )
        let entry = HistoryEntry(feature: .transcribe, speech: "raw", result: "clean", seconds: 12.0, metrics: metrics)
        try store.add(entry)
        let reopened = HistoryStore(directory: dir)
        let loaded = try #require(reopened.entries().first)
        #expect(loaded.metrics?.llmModel == "gpt-5.4-mini")

        let legacy = #"{"totalMs":1200,"asrMs":400,"llmMs":800,"speechEngine":"Qwen3-ASR 0.6B","llmProvider":"openai"}"#
        let decoded = try JSONDecoder().decode(HistoryPerformanceMetrics.self, from: Data(legacy.utf8))
        #expect(decoded.llmProvider == "openai")
        #expect(decoded.llmModel == nil)
    }

    @Test @MainActor func singleAndMultipleAlreadySummarizedRecordingsCreateNewOverlappingSummaries() async throws {
        final class SummaryStubCore: CoreService, @unchecked Sendable {
            private let lock = NSLock()
            private var seq = 0
            func process(_ request: ProcessRequest) async throws -> ProcessResult { ProcessResult(text: request.text, latencyMillis: 5) }
            func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok", latencyMillis: 5) }
            func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func presets() async throws -> [Preset] {
                [Preset(id: "openai", name: "OpenAI", baseURL: "https://api.openai.com/v1", signIn: false, models: ["gpt-5.4"], defaultModel: "gpt-5.4")]
            }
            func speechPresets() async throws -> [SpeechPreset] { [] }
            func languages() async throws -> [Language] { [] }
            func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
                let n = lock.withLock { seq += 1; return seq }
                return MeetingSummaryStartResult(jobID: "sum-\(n)")
            }
            func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
                MeetingSummaryPollResult(
                    seq: 1,
                    done: true,
                    result: MeetingSummaryResult(
                        title: "Summary \(request.jobID)",
                        body: "Body for \(request.jobID).",
                        takeaways: ["Point \(request.jobID)"],
                        todos: ["Task \(request.jobID)"],
                        latencyMillis: 10
                    )
                )
            }
            func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
                MeetingSummaryCancelResult(cancelled: true)
            }
        }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-nm-sum-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.nm.sum.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let model = AppModel(
            core: SummaryStubCore(),
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.languageModel = AppSettings.LanguageModel(preset: "openai", model: "gpt-5.4")

        let a = HistoryEntry(date: Date(timeIntervalSince1970: 100), feature: .transcribe, speech: "First note", result: "First note", seconds: 20)
        let b = HistoryEntry(date: Date(timeIntervalSince1970: 200), feature: .transcribe, speech: "Second note", result: "Second note", seconds: 25)
        _ = try model.historyStore.addAll([a, b])

        // Seed existing individual summaries for both recordings.
        let sA = HistoryArtifact(kind: .summary, sourceRecordingIDs: [a.id], seconds: 20, summary: KotoMeetingSummary(title: "Old A", body: "Body A"))
        let sB = HistoryArtifact(kind: .summary, sourceRecordingIDs: [b.id], seconds: 25, summary: KotoMeetingSummary(title: "Old B", body: "Body B"))
        try model.historyStore.saveArtifact(sA)
        try model.historyStore.saveArtifact(sB)

        // 1) Summarizing 1 already-summarized physical recording adds a NEW solo summary without deleting Old A.
        model.startHistoryBatchCombine(entries: [a])
        for _ in 0..<80 where model.activeHistoryBatchJob != nil {
            try await Task.sleep(for: .milliseconds(20))
        }
        let linkedAfterSingle = model.artifacts(forRecordingID: a.id, kind: .summary)
        #expect(linkedAfterSingle.count == 2)
        #expect(linkedAfterSingle.contains(where: { $0.id == sA.id }))

        // 2) Combining 2 already-summarized physical recordings creates an overlapping N:M summary without deleting Old A or Old B.
        model.startHistoryBatchCombine(entries: [a, b])
        for _ in 0..<80 where model.activeHistoryBatchJob != nil {
            try await Task.sleep(for: .milliseconds(20))
        }
        let linkedA = model.artifacts(forRecordingID: a.id, kind: .summary)
        let linkedB = model.artifacts(forRecordingID: b.id, kind: .summary)
        #expect(linkedA.count == 3)
        #expect(linkedB.count == 2)
        #expect(linkedA.contains(where: { $0.id == sA.id }))
        #expect(linkedB.contains(where: { $0.id == sB.id }))
        #expect(linkedA.contains(where: { $0.sourceRecordingIDs.count == 2 }))
    }
}
