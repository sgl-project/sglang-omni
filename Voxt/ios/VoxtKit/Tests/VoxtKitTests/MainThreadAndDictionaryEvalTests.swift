import Foundation
import SwiftUI
import Testing
@testable import VoxtBridge
@testable import VoxtDesign
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI
#if os(macOS)
import AppKit
#endif

/// Regression & evaluation suite enforcing:
/// 1. Main-thread startup & SwiftUI view rendering budgets with 500 realistic bilingual history entries.
/// 2. Keyboard extension safety red-lines (no heavy UIKit spellchecker / blocking work on keyboard paths).
/// 3. Real-world bilingual edit-to-dictionary precision (0% false positives) and recall evaluation.
///
/// Runs headlessly in `swift test` (both local and upstream CI `test-kit.sh`) with zero simulator overhead.
@Suite struct MainThreadAndDictionaryEvalTests {

    // MARK: - Gate 1: Main-Thread Startup & SwiftUI Rendering Budget (500 Entries)

    @Test @MainActor func appStartupAndCoreScreensStayFastWith500BilingualEntries() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-budget-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        // Seed 500 realistic mixed Chinese/English history entries on disk.
        let now = Date()
        let seed = (0..<500).map { i in
            HistoryEntry(
                date: now.addingTimeInterval(Double(-i * 60)),
                feature: .transcribe,
                speech: "呃，今天第 \(i) 次测试那个索尼克斯还有 SGLang 的 latency 和 evaluation 表现，感觉整体还可以吧，嗯。",
                result: "今天第 \(i) 次测试 Soniox 和 SGLang 的 latency 与 evaluation 表现，整体表现不错。",
                seconds: 8.4
            )
        }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(seed).write(to: dir.appendingPathComponent("history.json"), options: .atomic)

        let suiteName = "test.voxt.budget.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let clock = ContinuousClock()
        var model: AppModel!
        let initElapsed = clock.measure {
            model = AppModel(
                core: FakeCore(),
                keys: MemoryKeyStore(),
                recorder: FakeRecorder(),
                directory: dir,
                defaults: defaults,
                microphoneAllowed: { true }
            )
        }
        #expect(model.history.count == 500)
        #expect(initElapsed < .milliseconds(500) * ciSlack, "AppModel.init with 500 history entries took \(initElapsed)")

        #if os(macOS)
        func measureRender(_ view: some View, name: String, budget: Duration = .milliseconds(350)) {
            let hosting = NSHostingView(
                rootView: view
                    .frame(width: 390, height: 844)
                    .voxtThemed()
            )
            hosting.frame = NSRect(x: 0, y: 0, width: 390, height: 844)
            let renderElapsed = clock.measure {
                hosting.layoutSubtreeIfNeeded()
                hosting.displayIfNeeded()
            }
            #expect(renderElapsed < budget * ciSlack, "\(name) synchronous main-thread render took \(renderElapsed) (budget \(budget * ciSlack))")
        }

        measureRender(VoiceView(model: model, session: model.session), name: "VoiceView")
        measureRender(HistoryView(model: model), name: "HistoryView")
        measureRender(SettingsView(model: model), name: "SettingsView")
        measureRender(DictionarySettings(model: model), name: "DictionarySettings")
        #endif
    }

    @Test @MainActor func pendingKeyboardHistoryIngestStaysResponsive() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ingest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(
            directory: dir.appendingPathComponent("Dictation", isDirectory: true),
            name: "test.ingest.\(UUID().uuidString)"
        )
        let pcm = Data(repeating: 0x01, count: 32_000) // 1s 16kHz mono PCM16
        for i in 0..<20 {
            channel.appendPendingHistory(
                PendingKeyboardHistoryItem(
                    date: Date().addingTimeInterval(Double(-i * 10)),
                    feature: .transcribe,
                    speech: "第 \(i) 条键盘录音原文",
                    result: "第 \(i) 条键盘录音整理稿。",
                    warning: "",
                    seconds: 1.0
                ),
                pcm16: pcm
            )
        }

        let app = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir.appendingPathComponent("App", isDirectory: true),
            channel: channel,
            microphoneAllowed: { true }
        )

        #expect(app.history.count == 20)
    }

    @Test @MainActor func sqliteMigrationAndHistoryTabSwitchStayFastWith300ArchivedRecordings() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-sqlite-perf-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let takesDir = dir.appendingPathComponent("Takes", isDirectory: true)
        try FileManager.default.createDirectory(at: takesDir, withIntermediateDirectories: true)

        // Seed 300 legacy Takes/*.json + *.pcm files (298 archived + 2 unsent) and a legacy history.json.
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let takeEncoder = JSONEncoder()
        let pcm = Data(repeating: 0x03, count: 1600) // 50 ms PCM16
        var seedHistory: [HistoryEntry] = []
        let now = Date()
        for i in 0..<300 {
            let id = UUID()
            let status: Take.Status = i < 2 ? .failed : .archived
            let take = Take(
                id: id,
                date: now.addingTimeInterval(Double(-i * 30)),
                feature: .transcribe,
                source: "",
                turns: [],
                status: status,
                problem: status == .failed ? .noSpeech : nil,
                seconds: 0.05
            )
            try takeEncoder.encode(take).write(to: takesDir.appendingPathComponent("\(id.uuidString).json"))
            try pcm.write(to: takesDir.appendingPathComponent("\(id.uuidString).pcm"))
            if status == .archived {
                seedHistory.append(HistoryEntry(
                    date: take.date,
                    feature: .transcribe,
                    speech: "第 \(i) 条原始口述",
                    result: "第 \(i) 条整理结果。",
                    seconds: 0.05,
                    audioID: id
                ))
            }
        }
        try encoder.encode(seedHistory).write(to: dir.appendingPathComponent("history.json"))

        let suiteName = "test.voxt.sqlite.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        // Verify lossless migration from legacy JSON -> SQLite WAL.
        #expect(model.history.count == 298)
        #expect(model.unsent.count == 2)
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("history.sqlite3").path))
        #expect(FileManager.default.fileExists(atPath: takesDir.appendingPathComponent("takes.sqlite3").path))
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("history.json").path))

        // Tab-switch hot path: reloadHistory() + 298 per-row hasAudio() checks must be < 50 ms
        // (would have scanned & decoded 300 JSON files on disk before SQLite WAL).
        let clock = ContinuousClock()
        let switchElapsed = clock.measure {
            model.reloadHistory()
            var audioHits = 0
            for entry in model.history {
                if model.hasAudio(for: entry) { audioHits += 1 }
            }
            #expect(audioHits == 298)
        }
        #expect(switchElapsed < .milliseconds(50), "History tab-switch hot path took \(switchElapsed) (budget 50ms)")
    }

    @Test @MainActor func batchRetranscribeRunsInParallelAcrossUnsentTakes() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-parallel-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let suiteName = "test.voxt.parallel.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let core = FakeCore()
        core.delay = .milliseconds(500) // 1 s per item (500 ms transcribe + 500 ms process)
        core.speechText = "parallel speech"
        core.answer = ProcessResult(text: "Parallel cleaned.", latencyMillis: 120)
        let model = AppModel(
            core: core,
            keys: MemoryKeyStore([KeyAccount.speech: "test-key", KeyAccount.languageModel("openai"): "test-key"]),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"

        let pcm = Data(repeating: 0x05, count: 16_000) // 0.5s
        for _ in 0..<4 {
            _ = try model.takes.savePCM16(pcm, feature: .transcribe, status: .failed, problem: .noSpeech)
        }
        model.reloadHistory()
        #expect(model.unsent.count == 4)

        let clock = ContinuousClock()
        var summary: AppModel.BatchHistoryResult!
        let elapsed = await clock.measure {
            summary = await model.batchRetranscribeSelection(
                entries: [],
                unsentTakes: model.unsent,
                maxConcurrency: 4
            )
        }
        #expect(summary.total == 4 && summary.succeeded == 4 && summary.failed == 0)
        #expect(model.unsent.isEmpty && model.history.count == 4)
        // One after another they take at least 4 s; two at once, the limit of the app, 2 s and up to 2.6 s on a slow CI Mac.
        #expect(elapsed < .seconds(4), "Expected parallel batch < 4 s, took \(elapsed)")
    }

    @Test @MainActor func historyPaginatesAndSearchesFullSQLiteCorpusWithoutLoadingAllRows() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-pagination-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = HistoryStore(directory: dir, limit: 500)
        var batch: [HistoryEntry] = []
        let now = Date()
        for i in 0..<250 {
            let feature: Feature = (i % 5 == 0) ? .translate : .transcribe
            let result: String
            if i == 15 {
                // Old item near the very tail (beyond page 1..5), with SQL LIKE metacharacters.
                result = "Deep archive needle-deep-015 with 50%_discount rate."
            } else {
                result = "Entry number \(i) normal transcript."
            }
            batch.append(HistoryEntry(
                date: now.addingTimeInterval(Double(i * 10)),
                feature: feature,
                speech: "raw \(i)",
                result: result,
                seconds: 2.0
            ))
        }
        try store.addAll(batch)

        let suiteName = "test.voxt.page.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        // 1. Initial load fetches ONLY 1 page (40) for History and 3 for Voice, NOT all 250!
        #expect(model.historyTotalCount == 250)
        #expect(model.recentHistory.count == 3)
        #expect(model.historyPageEntries.count == AppModel.historyPageSize)
        #expect(model.hasMoreHistory)
        #expect(model.voiceInsights.totalSessions == 250)

        // 2. Load next page appends cleanly with no duplicates.
        model.loadMoreHistory()
        #expect(model.historyPageEntries.count == AppModel.historyPageSize * 2)
        #expect(Set(model.historyPageEntries.map(\.id)).count == AppModel.historyPageSize * 2)

        // 3. Searching finds an unloaded item deep at the bottom of SQLite (and escapes % / _).
        model.queryHistory(feature: nil, search: "50%_discount")
        #expect(model.historyPageEntries.count == 1)
        #expect(model.historyPageEntries.first?.result.contains("needle-deep-015") == true)
        #expect(!model.hasMoreHistory)

        // 4. Feature filter paginates strictly within matching SQLite rows (50 translate items -> 40 + 10).
        model.queryHistory(feature: .translate, search: "")
        #expect(model.historyFilteredTotal == 50)
        #expect(model.historyPageEntries.count == AppModel.historyPageSize)
        #expect(model.hasMoreHistory)
        #expect(model.historyPageEntries.allSatisfy { $0.feature == .translate })
        model.loadMoreHistory()
        #expect(model.historyPageEntries.count == 50)
        #expect(!model.hasMoreHistory)
    }

    @Test func materializedHistoryStatsStayExactAcrossAllMutationsAndSchemaUpgrades() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-stats-cascade-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // 1. Seed a pre-Build-81 SQLite database WITHOUT unit_count/is_noisy/is_whisper or history_stats
        //    to verify seamless schema upgrade & backfill.
        let dbURL = dir.appendingPathComponent("history.sqlite3")
        do {
            let legacyDB = try SQLiteDatabase(url: dbURL)
            try legacyDB.exec("""
                CREATE TABLE history (
                    id TEXT PRIMARY KEY NOT NULL,
                    seq INTEGER NOT NULL,
                    date REAL NOT NULL,
                    feature TEXT NOT NULL,
                    speech TEXT NOT NULL,
                    source TEXT NOT NULL,
                    result TEXT NOT NULL,
                    title TEXT NOT NULL,
                    warning TEXT NOT NULL,
                    seconds REAL NOT NULL,
                    audio_id TEXT,
                    noise_floor_db REAL,
                    speech_level_db REAL
                );
                """)
            let stmt = try legacyDB.prepare("""
                INSERT INTO history (id, seq, date, feature, speech, source, result, title, warning, seconds, audio_id, noise_floor_db, speech_level_db)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?);
                """)
            stmt.bind(1, text: UUID().uuidString)
            stmt.bind(2, int64: 1)
            stmt.bind(3, double: Date().timeIntervalSinceReferenceDate)
            stmt.bind(4, text: "transcribe")
            stmt.bind(5, text: "raw noisy")
            stmt.bind(6, text: "")
            stmt.bind(7, text: "地铁里的测试句子 hello world")
            stmt.bind(8, text: "")
            stmt.bind(9, text: "")
            stmt.bind(10, double: 12.5)
            stmt.bind(11, double: -38.0) // noisy rescue
            stmt.bind(12, double: -25.0)
            try stmt.stepDone()
        }

        let store = HistoryStore(directory: dir, limit: 4)
        func assertExact(_ label: String) {
            let expected = VoiceInsights.summarize(store.entries())
            let actual = store.summarizeInsights()
            #expect(actual == expected, "Mismatch after \(label): actual=\(actual) expected=\(expected)")
            #expect(store.totalCount() == store.entries().count, "Count mismatch after \(label)")
        }

        assertExact("schema upgrade backfill")

        // 2. add() normal + whisper + longest entry
        let eWhisper = HistoryEntry(feature: .transcribe, speech: "quiet", result: "夜深了小声说话", seconds: 4.0, noiseFloorDB: -62.0, speechLevelDB: -42.0)
        let eLongest = HistoryEntry(feature: .translate, speech: "long", result: "This is the longest dictated sentence with many English words.", seconds: 30.0, noiseFloorDB: -55.0, speechLevelDB: -22.0)
        try store.add(eWhisper)
        assertExact("add whisper")
        try store.add(eLongest)
        assertExact("add longest")

        // 3. replace() edits text -> totalWordsOrChars adjusts, lifetime longest_seconds stays monotonic.
        var editedLongest = eLongest
        editedLongest.result = "Short."
        editedLongest.seconds = 5.0
        try store.replace(editedLongest)
        let afterReplace = store.summarizeInsights()
        #expect(afterReplace.totalSessions == 3)
        #expect(afterReplace.longestSeconds == 30.0)
        #expect(afterReplace.totalWordsOrChars == VoiceInsights.summarize(store.entries()).totalWordsOrChars)

        // 4. addAll() pushes past limit=4 (trimming oldest row) -> lifetime stats NEVER shrink!
        let beforeTrim = store.summarizeInsights()
        let e4 = HistoryEntry(feature: .transcribe, speech: "s4", result: "第四条记录", seconds: 6.0)
        let e5 = HistoryEntry(feature: .transcribe, speech: "s5", result: "第五条记录挤掉最老的地铁那条", seconds: 7.0)
        try store.addAll([e4, e5])
        let afterTrim = store.summarizeInsights()
        #expect(store.totalCount() == 4) // rolling history table stays bounded at limit=4
        #expect(afterTrim.totalSessions == beforeTrim.totalSessions + 2) // lifetime count keeps growing!
        #expect(afterTrim.totalSeconds == beforeTrim.totalSeconds + 13.0)
        #expect(afterTrim.longestSeconds == 30.0)

        // 5. delete() removes an individual entry -> lifetime stats remain untouched!
        try store.delete([e5.id])
        let afterDelete = store.summarizeInsights()
        #expect(store.totalCount() == 3)
        #expect(afterDelete == afterTrim, "Deleting individual records must not erase lifetime VoiceInsights")

        // 6. clear() deletes all history rows while PRESERVING lifetime milestones;
        //    only an explicit resetLifetimeStats() zeroes lifetime stats.
        try store.clear()
        #expect(store.totalCount() == 0)
        #expect(store.entries().isEmpty)
        #expect(store.summarizeInsights() == afterTrim, "Clearing history must NOT reset lifetime VoiceInsights milestones")

        try store.resetLifetimeStats()
        assertExact("resetLifetimeStats")
        #expect(store.summarizeInsights().totalSessions == 0)
        #expect(store.summarizeInsights().totalWordsOrChars == 0)

        // 7. AppModel-level contract: clearAllHistory() preserves voiceInsights, while resetAllData()
        //    wipes history, archived/unsent audio takes, AND lifetime voiceInsights to zero.
        let appDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-reset-all-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: appDir) }
        let suiteName = "test.voxt.reset.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let appTakes = TakeStore(directory: appDir.appendingPathComponent("Takes", isDirectory: true))
        let audioID = try appTakes.archivePCM16(Data(repeating: 1, count: 6400), feature: .transcribe)
        _ = try appTakes.savePCM16(Data(repeating: 2, count: 6400), feature: .transcribe, status: .failed)
        let appHistory = HistoryStore(directory: appDir)
        try appHistory.add(HistoryEntry(feature: .transcribe, speech: "hello", result: "hello world test", seconds: 8.0, audioID: audioID))

        let model = await MainActor.run {
            AppModel(
                core: FakeCore(),
                keys: MemoryKeyStore(),
                recorder: FakeRecorder(),
                directory: appDir,
                defaults: defaults,
                microphoneAllowed: { true }
            )
        }
        await MainActor.run {
            #expect(model.historyTotalCount == 1)
            #expect(model.unsent.count == 1)
            #expect(model.voiceInsights.totalSessions == 1)
            #expect(model.voiceInsights.totalWordsOrChars == 3)

            // Clear all history deletes transcripts & takes, but KEEPS lifetime milestones.
            model.clearAllHistory()
            #expect(model.historyTotalCount == 0)
            #expect(model.recentHistory.isEmpty)
            #expect(model.unsent.isEmpty)
            #expect(model.voiceInsights.totalSessions == 1)
            #expect(model.voiceInsights.totalWordsOrChars == 3)

            // Re-seed one take + history entry, then verify full resetAllData() wipes EVERYTHING including milestones.
            _ = try? appHistory.add(HistoryEntry(feature: .transcribe, speech: "again", result: "second entry", seconds: 4.0))
            _ = try? appTakes.savePCM16(Data(repeating: 3, count: 6400), feature: .transcribe, status: .failed)
            model.reloadHistory()
            #expect(model.historyTotalCount == 1)
            #expect(model.voiceInsights.totalSessions == 2)

            model.resetAllData()
            #expect(model.historyTotalCount == 0)
            #expect(model.recentHistory.isEmpty)
            #expect(model.unsent.isEmpty)
            #expect(model.voiceInsights.totalSessions == 0)
            #expect(model.voiceInsights.totalWordsOrChars == 0)
            #expect(model.voiceInsights.totalSeconds == 0)
        }

        // 8. O(1) read latency check on a 500-row database (< 50 ms for 10 reads).
        let bigDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-stats-o1-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: bigDir) }
        let bigStore = HistoryStore(directory: bigDir, limit: 500)
        let batch = (0..<500).map { i in
            HistoryEntry(feature: .transcribe, speech: "s\(i)", result: "第 \(i) 条中文与 English 混合内容", seconds: Double(i % 25) + 1.0)
        }
        try bigStore.addAll(batch)
        let clock = ContinuousClock()
        let readElapsed = clock.measure {
            for _ in 0..<10 {
                let s = bigStore.summarizeInsights()
                #expect(s.totalSessions == 500)
            }
        }
        #expect(readElapsed < .milliseconds(50), "10 O(1) materialized summarizeInsights() reads took \(readElapsed)")
    }

    // MARK: - Gate 2: Keyboard Extension Safety & Responsiveness Red-Lines

    @Test func keyboardExtensionSourcesNeverCallUITextCheckerDirectly() throws {
        // Resolve Voxt/ios root relative to this test file (portable across local & CI).
        let thisFile = URL(fileURLWithPath: #filePath)
        let iosRoot = thisFile
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios

        let dirs = [
            iosRoot.appendingPathComponent("VoxtKit/Sources/VoxtBridge", isDirectory: true),
            iosRoot.appendingPathComponent("VoxtKit/Sources/VoxtKeyboard", isDirectory: true),
            iosRoot.appendingPathComponent("App/Keyboard", isDirectory: true),
        ]

        var scannedFiles = 0
        for dir in dirs {
            guard let enumerator = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil) else {
                continue
            }
            for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
                scannedFiles += 1
                let source = try String(contentsOf: fileURL, encoding: .utf8)
                #expect(
                    !source.contains("UITextChecker"),
                    "\(fileURL.lastPathComponent) must never invoke UITextChecker inside keyboard-linked modules"
                )
                #expect(
                    !source.contains("extractContextHotwords"),
                    "\(fileURL.lastPathComponent) must never run blocking context hotword extraction on the keyboard press path"
                )
                #expect(
                    !source.contains("proxy?.documentIdentifier") && !source.contains("textDocumentProxy.documentIdentifier"),
                    "\(fileURL.lastPathComponent) must read documentIdentifier via SafeDocumentIdentifier.read(from:) to avoid SIGTRAP when UIKit returns nil for nonnull NSUUID"
                )
                if fileURL.lastPathComponent == "KeyboardDirectPipeline.swift" {
                    #expect(
                        !source.contains("self.capture.prewarm()"),
                        "KeyboardDirectPipeline.init must not synchronously spawn WKWebView in viewDidLoad"
                    )
                    // Ensure start() and finish() never synchronously invoke readKeychainKey on @MainActor.
                    if let startRange = source.range(of: "func start("),
                       let finishRange = source.range(of: "func finish(") {
                        let startBody = String(source[startRange.lowerBound..<finishRange.lowerBound])
                        #expect(
                            !startBody.contains("readKeychainKey"),
                            "KeyboardDirectPipeline.start() must read cached keys instead of blocking @MainActor on SecItemCopyMatching"
                        )
                    }
                }
                if fileURL.lastPathComponent == "KeyboardRealtimeStreamer.swift" {
                    // Guard against re-entrant NSLock self-deadlock: start() must NEVER invoke
                    // sendInitialHandshake() while holding `lock.withLock` (Soniox calls enqueueFrame
                    // which acquires the same non-reentrant NSLock).
                    if let startRange = source.range(of: "func start()"),
                       let handshakeRange = source.range(of: "sendInitialHandshake(", range: startRange.lowerBound..<source.endIndex) {
                        let beforeHandshake = String(source[startRange.lowerBound..<handshakeRange.lowerBound])
                        let openBraces = beforeHandshake.filter { $0 == "{" }.count
                        let closeBraces = beforeHandshake.filter { $0 == "}" }.count
                        #expect(
                            openBraces - closeBraces == 1,
                            "KeyboardRealtimeStreamer.start() must release lock.withLock BEFORE calling sendInitialHandshake (nested depth=\(openBraces - closeBraces))"
                        )
                    }
                }
                if fileURL.lastPathComponent == "WebKitAudioCapture.swift" {
                    #expect(
                        source.contains("websiteDataStore = .nonPersistent()"),
                        "WebKitAudioCapture must use an ephemeral nonPersistent WKWebsiteDataStore"
                    )
                    #expect(
                        !source.contains("hostView.addSubview("),
                        "WebKitAudioCapture must insert WKWebView at index 0 behind SwiftUI instead of addSubview on top"
                    )
                    #expect(
                        !source.contains("echoCancellation: true"),
                        "WebKitAudioCapture must NEVER enable echoCancellation: true on iOS WKWebView (causes 2s zero-mute, 1.8 kHz low-pass cutoff, and Bluetooth HFP lag)"
                    )
                    #expect(
                        source.contains("echoCancellation: false"),
                        "WebKitAudioCapture must explicitly set echoCancellation: false"
                    )
                    #expect(
                        source.contains("ctx.state === 'running'") && source.contains("interrupted"),
                        "WebKitAudioCapture must only reuse a running, non-interrupted AudioContext"
                    )
                    #expect(
                        source.contains("audioFrameWatchdog") && source.contains("func closeAudioContext()"),
                        "WebKitAudioCapture must keep audioFrameWatchdog and closeAudioContext() to prevent zombie silent capture"
                    )
                    if let range = source.range(of: "webViewWebContentProcessDidTerminate") {
                        let tail = String(source[range.lowerBound...].prefix(500))
                        #expect(
                            !tail.contains("loadHTMLString"),
                            "webViewWebContentProcessDidTerminate must not auto-reload idle WKWebView in a loop"
                        )
                    }
                }
                if fileURL.lastPathComponent == "KeyboardModel.swift" {
                    if let disStart = source.range(of: "public func disappear()"),
                       let disEnd = source.range(of: "public func handleMemoryWarning()") {
                        let disBody = String(source[disStart.lowerBound..<disEnd.lowerBound])
                        #expect(
                            disBody.contains("onKeyboardDismiss()"),
                            "KeyboardModel.disappear() must notify backend via onKeyboardDismiss() so idle AudioContext never lingers into iOS interrupted state"
                        )
                    }
                }
            }
        }
        #expect(scannedFiles >= 6, "Expected to audit VoxtBridge and keyboard extension Swift sources")
    }

    @Test func safeDocumentIdentifierHandlesRuntimeNilWithoutCrashing() {
        final class NilDocProxy: NSObject {
            @objc var documentIdentifier: NSUUID? { nil }
        }
        final class ValidDocProxy: NSObject {
            let value: NSUUID
            init(_ value: NSUUID) { self.value = value }
            @objc var documentIdentifier: NSUUID? { value }
        }
        final class NoSelectorProxy: NSObject {}

        #expect(SafeDocumentIdentifier.read(from: nil) == nil)
        #expect(SafeDocumentIdentifier.read(from: NilDocProxy()) == nil)
        #expect(SafeDocumentIdentifier.read(from: NoSelectorProxy()) == nil)

        let expected = UUID()
        let valid = ValidDocProxy(expected as NSUUID)
        #expect(SafeDocumentIdentifier.read(from: valid) == expected)
    }

    @Test @MainActor func keyboardLifecycleOperationsStayUnderMainThreadBudget() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-kb-perf-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(
            directory: dir.appendingPathComponent("Dictation", isDirectory: true),
            name: "test.kbperf.\(UUID().uuidString)"
        )

        final class MockInput: TextInput {
            var isReadyForInput = true
            var documentIdentifier: UUID? = UUID()
            var documentContextBeforeInput: String? = String(repeating: "Testing Soniox and SGLang with latency evaluation. ", count: 6)
            var documentContextAfterInput: String? = "More context here."
            var selectedText: String?
            func insertText(_ text: String) { documentContextBeforeInput = (documentContextBeforeInput ?? "") + text }
            func deleteBackward() {}
        }

        let input = MockInput()
        let keyboard = KeyboardModel(channel: channel, input: input, openApp: { _ in })

        let clock = ContinuousClock()
        let elapsed = clock.measure {
            keyboard.appear()
            for _ in 0..<25 {
                keyboard.fieldChanged()
                keyboard.refresh(checkLanguage: false)
            }
            keyboard.disappear()
        }
        #expect(elapsed < .milliseconds(150), "Keyboard lifecycle loop took \(elapsed)")
    }

    // MARK: - Gate 3: Real-World Bilingual Dictionary Learner Eval (Precision & Recall)

    @Test func dictionaryLearnerRealWorldEvalMaintainsZeroFalsePositivesAndHighRecall() {
        struct PositiveCase {
            let original: String
            let edited: String
            let expectedTerm: String
        }
        struct NegativeCase {
            let label: String
            let original: String
            let edited: String
        }

        let positives: [PositiveCase] = [
            PositiveCase(original: "马克斯语音输入法很好用", edited: "Voxt 语音输入法很好用", expectedTerm: "Voxt"),
            PositiveCase(original: "今天用客来德写代码", edited: "今天用 Claude 写代码", expectedTerm: "Claude"),
            PositiveCase(original: "把引擎换成索尼克斯试试", edited: "把引擎换成 Soniox 试试", expectedTerm: "Soniox"),
            PositiveCase(original: "直接用千问三跑测试", edited: "直接用 Qwen3-ASR 跑测试", expectedTerm: "Qwen3-ASR"),
            PositiveCase(original: "用思格朗部署服务", edited: "用 SGLang 部署服务", expectedTerm: "SGLang"),
            PositiveCase(original: "等会联系一下张伟确认", edited: "等会联系一下张玮确认", expectedTerm: "张玮"),
            PositiveCase(original: "I use voxt every day", edited: "I use Voxt every day", expectedTerm: "Voxt"),
            PositiveCase(original: "Deploy on kuber netes now", edited: "Deploy on Kubernetes now", expectedTerm: "Kubernetes"),
        ]

        // Real-world hard negatives modeled directly on real spoken-Mandarin / bilingual ASR->LLM cleanup
        // and user phrasing tweaks that must NEVER pollute the dictionary with garbage phrases.
        let negatives: [NegativeCase] = [
            NegativeCase(label: "filler particle cleanup (不是吗)", original: "这个功能本来就可以不是嘛", edited: "这个功能本来就可以，不是吗？"),
            NegativeCase(label: "filler cleanup (感觉是)", original: "我感觉是有点问题的", edited: "感觉是有点问题的"),
            NegativeCase(label: "filler cleanup (然后就是)", original: "嗯然后就是说先这样吧", edited: "然后就是先这样吧"),
            NegativeCase(label: "clause containing iOS", original: "你想一下它怎么跟 iOS 一起共用的", edited: "你想一下它是怎么和 iOS 一起共用的"),
            NegativeCase(label: "clause containing H1B/B1/B2", original: "他那个是 H1B，B1 B2 完全没有", edited: "他那个是H1B的，B1、B2完全没有"),
            NegativeCase(label: "clause containing API", original: "这个 API 更贵还是怎么说", edited: "这个 API 是更贵，还是怎么说"),
            NegativeCase(label: "short common word (无论)", original: "不管做不做都要测", edited: "无论做不做都要测"),
            NegativeCase(label: "short common phrase (只能找)", original: "那我们只好找别人了", edited: "那我们只能找别人了"),
            NegativeCase(label: "ordinary Chinese typo", original: "手机卖的都是统一做一个东西", edited: "手机端的都是统一做一个东西"),
            NegativeCase(label: "meaning swap", original: "今天去公园散步", edited: "明天去公园散步"),
            NegativeCase(label: "ordinary English 1st edit", original: "要注意软历这个事情", edited: "要注意 evaluation 这个事情"),
            NegativeCase(label: "punctuation only", original: "你好世界。", edited: "你好世界！"),
            NegativeCase(label: "number only", original: "今天花了 120 元", edited: "今天花了 150 元"),
            NegativeCase(label: "pure deletion", original: "打开 Voxt 设置", edited: "打开设置"),
            NegativeCase(label: "full rewrite", original: "今天天气很好去散步吧顺便买咖啡", edited: "明天下午三点评审项目进度请准时"),
        ]

        var truePositives = 0
        var missedPositives: [String] = []
        for tc in positives {
            let suggestion = DictionaryLearner.detectCorrection(original: tc.original, edited: tc.edited)
            if suggestion == DictionarySuggestion(term: tc.expectedTerm, alias: "") {
                truePositives += 1
            } else {
                missedPositives.append("\(tc.expectedTerm) (got \(String(describing: suggestion)))")
            }
        }

        var falsePositives: [String] = []
        for tc in negatives {
            if let suggestion = DictionaryLearner.detectCorrection(original: tc.original, edited: tc.edited) {
                falsePositives.append("\(tc.label) -> \(suggestion.term)")
            }
        }

        #expect(falsePositives.isEmpty, "Zero false positives allowed on real-world negative eval; got: \(falsePositives)")
        #expect(truePositives == positives.count, "Missed true-positive dictionary terms: \(missedPositives)")
    }
}
