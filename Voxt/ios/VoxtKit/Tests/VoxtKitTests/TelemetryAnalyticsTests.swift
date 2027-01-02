import Foundation
import SQLite3
import SwiftUI
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct TelemetryAnalyticsTests {
    @Test func diagnosticsStorePersistsTelemetryAndFiltersByWindow() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-telemetry-store-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try DiagnosticsStore(url: dir.appendingPathComponent("diag.sqlite"))
        let now = Date()

        let recent = DiagnosticsStore.TelemetryRun(
            timestamp: now.addingTimeInterval(-600),
            stage: "utterance",
            speechProvider: "Qwen3-ASR 1.7B",
            llmProvider: "Qwen3-4B",
            audioDurationMs: 4200,
            totalMs: 1200,
            dspMs: 80,
            asrMs: 620,
            llmMs: 500,
            success: true,
            batteryBeforePct: 80,
            batteryAfterPct: 79,
            batteryDeltaPct: 1.0,
            batteryCharging: false,
            residentMB: 1850,
            peakResidentMB: 2150,
            thermalState: "fair",
            modelLoadMs: 360,
            wasColdLoad: true,
            wasCompiled: false,
            memoryMode: "turns",
            idleUnloadSec: 300,
            detail: "promptMode=instruct"
        )
        let old8Days = DiagnosticsStore.TelemetryRun(
            timestamp: now.addingTimeInterval(-8 * 86_400),
            stage: "utterance",
            speechProvider: "Apple Speech",
            llmProvider: "OpenAI",
            totalMs: 900,
            success: true
        )
        store.recordTelemetryRun(old8Days)
        store.recordTelemetryRun(recent)
        // Duplicate ID must be ignored via UNIQUE index on id.
        store.recordTelemetryRun(recent)

        let lastHour = store.queryTelemetryRuns(since: TelemetryTimeWindow.hour1.cutoffDate(from: now))
        #expect(lastHour.count == 1)
        #expect(lastHour[0].speechProvider == "Qwen3-ASR 1.7B")
        #expect(lastHour[0].peakResidentMB == 2150)
        #expect(lastHour[0].modelLoadMs == 360)
        #expect(lastHour[0].wasColdLoad == true)
        #expect(lastHour[0].memoryMode == "turns")
        #expect(lastHour[0].idleUnloadSec == 300)
        #expect(lastHour[0].detail == "promptMode=instruct")

        let all = store.queryTelemetryRuns()
        #expect(all.count == 2)

        store.clearTelemetryRuns()
        #expect(store.queryTelemetryRuns().isEmpty)
    }

    @Test func summarizeComputesExactLatencyErrorsProvidersGapBucketsAndUnpluggedBatteryDrain() {
        let now = Date()
        let runs: [DiagnosticsStore.TelemetryRun] = [
            .init(
                timestamp: now.addingTimeInterval(-1200),
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                llmProvider: "Qwen3-4B",
                totalMs: 1000,
                dspMs: 100,
                asrMs: 500,
                llmMs: 400,
                success: true,
                batteryDeltaPct: 1.0,
                batteryCharging: false,
                peakResidentMB: 2200,
                thermalState: "nominal",
                modelLoadMs: 360,
                wasColdLoad: true
            ),
            .init(
                timestamp: now.addingTimeInterval(-1180), // gap 20s (<30s)
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                llmProvider: "OpenAI",
                totalMs: 2000,
                dspMs: 120,
                asrMs: 600,
                llmMs: 1280,
                success: false,
                errorCategory: "llm",
                batteryDeltaPct: 3.0,
                batteryCharging: true, // charging must NOT count as drain
                peakResidentMB: 2400,
                thermalState: "fair"
            ),
            .init(
                timestamp: now.addingTimeInterval(-1135), // gap 45s (30-60s)
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                totalMs: 900,
                asrMs: 400,
                success: true
            ),
            .init(
                timestamp: now.addingTimeInterval(-955), // gap 180s (1-5m)
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                totalMs: 800,
                asrMs: 350,
                success: true
            ),
            .init(
                timestamp: now.addingTimeInterval(-535), // gap 420s (5-10m)
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                totalMs: 700,
                asrMs: 300,
                success: true
            ),
            .init(
                timestamp: now.addingTimeInterval(-300),
                stage: "ane_compile",
                speechProvider: "Qwen3-ASR 1.7B",
                totalMs: 32_000,
                success: true,
                batteryDeltaPct: 2.0,
                batteryCharging: false,
                peakResidentMB: 2600,
                thermalState: "serious",
                modelLoadMs: 32_000,
                wasColdLoad: true,
                wasCompiled: true
            ),
            .init(
                timestamp: now.addingTimeInterval(-2 * 86_400), // gap >10m
                stage: "utterance",
                speechProvider: "Apple Speech",
                llmProvider: "OpenAI",
                totalMs: 600,
                success: true,
                batteryDeltaPct: 0.5,
                batteryCharging: false,
                thermalState: "nominal"
            ),
        ]

        let h1 = TelemetryAnalytics.summarize(runs: runs, window: .hour1, now: now)
        #expect(h1.totalRuns == 6)
        #expect(h1.errorCount == 1)
        #expect(h1.totalUnpluggedBatteryDrainPct == 3.0) // 1.0 + 2.0, excludes charging 3.0
        #expect(h1.maxPeakMB == 2600)
        #expect(h1.coldLoadCount == 2)
        #expect(h1.avgModelLoadMs == 16_180)
        #expect(h1.utteranceGapCounts["<30s"] == 1)
        #expect(h1.utteranceGapCounts["30-60s"] == 1)
        #expect(h1.utteranceGapCounts["1-5m"] == 1)
        #expect(h1.utteranceGapCounts["5-10m"] == 1)
        #expect(h1.buckets.count == 12)
        #expect(h1.providerBreakdown.contains(where: { $0.role == "speech" && $0.provider == "Qwen3-ASR 1.7B" && $0.count == 6 }))
        #expect(h1.providerBreakdown.contains(where: { $0.role == "language" && $0.provider == "OpenAI" && $0.errorCount == 1 }))
        #expect(h1.stageBreakdown.contains(where: { $0.stage == "ane_compile" && $0.batteryDrainPct == 2.0 }))

        for window in TelemetryTimeWindow.allCases {
            let s = TelemetryAnalytics.summarize(runs: runs, window: window, now: now)
            #expect(s.buckets.count == window.bucketCount)
        }

        let d7 = TelemetryAnalytics.summarize(runs: runs, window: .day7, now: now)
        #expect(d7.totalRuns == 7)
        #expect(d7.totalUnpluggedBatteryDrainPct == 3.5)
        #expect(d7.utteranceGapCounts[">10m"] == 1)
    }

    @Test func exportBundleIncludesPerformanceMetricsJSON() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-perf-zip-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let log = DiagnosticsLog(audioComparisonDir: dir.appendingPathComponent("audio"), databaseURL: dir.appendingPathComponent("diag.sqlite"))
        var cfg = DiagnosticsConfig()
        cfg.enabled = true
        log.setConfig(cfg)
        log.recordTelemetryRun(.init(
            stage: "utterance",
            speechProvider: "Apple Speech",
            llmProvider: "OpenAI",
            totalMs: 750,
            dspMs: 50,
            asrMs: 300,
            llmMs: 400,
            success: true,
            batteryDeltaPct: 0.5,
            batteryCharging: false,
            peakResidentMB: 180,
            thermalState: "nominal"
        ))

        let zipURL = try log.exportBundle(
            appVersion: "1.0.0 (141)",
            osVersion: "iOS 27.0",
            speechSummary: "Apple Speech",
            llmSummary: "OpenAI",
            preferZip: true,
            to: dir.appendingPathComponent("out")
        )
        let data = try Data(contentsOf: zipURL)
        #expect(data.range(of: Data("performance_metrics.json".utf8)) != nil, "Exported diagnostics ZIP must include performance_metrics.json")
        #expect(data.range(of: Data("telemetry_metrics.json".utf8)) == nil)
    }

    @Test func legacy20ColumnSQLiteSchemaMigratesWithoutLosingRows() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-legacy-schema-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let dbURL = dir.appendingPathComponent("diag.sqlite")

        var rawDB: OpaquePointer?
        #expect(sqlite3_open(dbURL.path, &rawDB) == SQLITE_OK)
        let createLegacySQL = """
            CREATE TABLE telemetry_runs (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL,
                ts REAL NOT NULL,
                source TEXT NOT NULL,
                stage TEXT NOT NULL,
                speech_provider TEXT NOT NULL,
                llm_provider TEXT NOT NULL,
                audio_ms INTEGER,
                total_ms INTEGER,
                dsp_ms INTEGER,
                asr_ms INTEGER,
                llm_ms INTEGER,
                success INTEGER NOT NULL,
                error_category TEXT,
                battery_before INTEGER,
                battery_after INTEGER,
                battery_delta REAL,
                battery_charging INTEGER NOT NULL,
                resident_mb REAL,
                peak_mb REAL,
                thermal_state TEXT NOT NULL
            );
            INSERT INTO telemetry_runs (
                id, ts, source, stage, speech_provider, llm_provider,
                audio_ms, total_ms, dsp_ms, asr_ms, llm_ms,
                success, error_category,
                battery_before, battery_after, battery_delta, battery_charging,
                resident_mb, peak_mb, thermal_state
            ) VALUES (
                '\(UUID().uuidString)', \(Date().timeIntervalSince1970), 'app', 'utterance', 'Soniox', 'OpenAI',
                3000, 900, 50, 450, 400,
                1, NULL, 90, 89, 1.0, 0, 120.0, 150.0, 'nominal'
            );
            """
        #expect(sqlite3_exec(rawDB, createLegacySQL, nil, nil, nil) == SQLITE_OK)
        sqlite3_close(rawDB)

        let store = try DiagnosticsStore(url: dbURL)
        store.recordTelemetryRun(.init(
            stage: "model_load",
            speechProvider: "Qwen3-ASR 1.7B",
            totalMs: 420,
            success: true,
            modelLoadMs: 420,
            wasColdLoad: true,
            wasCompiled: false,
            memoryMode: "turns",
            idleUnloadSec: 300,
            detail: "warm_reload"
        ))
        let rows = store.queryTelemetryRuns()
        #expect(rows.count == 2)
        let migratedRow = rows.first { $0.speechProvider == "Soniox" }
        #expect(migratedRow?.totalMs == 900)
        #expect(migratedRow?.modelLoadMs == nil)
        let newRow = rows.first { $0.stage == "model_load" }
        #expect(newRow?.modelLoadMs == 420)
        #expect(newRow?.detail == "warm_reload")
    }

    @Test func freshDiagnosticsLogSetConfigFalsePreservesExistingRowsUntilExplicitToggleOff() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-config-preserve-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("diag.sqlite")

        let writer = DiagnosticsLog(databaseURL: dbURL)
        writer.setConfig(DiagnosticsConfig(enabled: true))
        writer.recordTelemetryRun(.init(stage: "utterance", speechProvider: "Apple Speech", totalMs: 500, success: true))
        #expect(writer.queryTelemetryRuns().count == 1)

        // Fresh process launch whose persisted setting is enabled=false must NOT wipe prior rows on first setConfig.
        let fresh = DiagnosticsLog(databaseURL: dbURL)
        fresh.setConfig(DiagnosticsConfig(enabled: false))
        #expect(fresh.queryTelemetryRuns().count == 1)

        // Explicit user toggle true -> false MUST clear rows immediately.
        fresh.setConfig(DiagnosticsConfig(enabled: true))
        fresh.setConfig(DiagnosticsConfig(enabled: false))
        #expect(fresh.queryTelemetryRuns().isEmpty)
    }

    @MainActor
    @Test func voiceSessionEndToEndRecordsSuccessCleanupOffAndFailureIntoSummary() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-vs-perf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let diag = DiagnosticsLog(databaseURL: dir.appendingPathComponent("diag.sqlite"))
        diag.setConfig(DiagnosticsConfig(enabled: true))
        let history = HistoryStore(directory: dir)
        let core = FakeCore()
        core.answer = ProcessResult(text: "Hello world.", profile: "transcribe:cleanup", latencyMillis: 12)
        let keys = MemoryKeyStore()
        try keys.setKey("sk-test", for: KeyAccount.languageModel("openai"))
        let recorder = FakeRecorder()
        let speech = FakeSpeech("um hello world")

        var settings = AppSettings()
        settings.general.mainLanguage = "en"
        settings.transcribe.cleanup = true

        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: keys,
            history: history,
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.diagnostics = diag
        env.telemetrySource = "app"

        // 1. Success with cleanup ON -> records llmMs and llmProvider.
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { settings })
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == .done)

        // 2. Success with cleanup OFF -> llmMs must be nil and llmProvider must be empty (never fake 3 ms).
        var noCleanupSettings = settings
        noCleanupSettings.transcribe.cleanup = false
        let noCleanupSession = VoiceSession(environment: env, feature: .transcribe, settings: { noCleanupSettings })
        await noCleanupSession.start()
        noCleanupSession.stop()
        await noCleanupSession.settled()
        #expect(noCleanupSession.state == .done)

        // 3. Keyboard host source tag + failure path.
        var kbEnv = env
        kbEnv.telemetrySource = "keyboard_host"
        let failingSpeech = FakeSpeech("", error: SpeechError.noSpeech)
        kbEnv.speech = { _, _ in failingSpeech }
        let kbSession = VoiceSession(environment: kbEnv, feature: .transcribe, settings: { settings })
        await kbSession.start()
        kbSession.stop()
        await kbSession.settled()

        let runs = diag.queryTelemetryRuns()
        #expect(runs.count == 3)
        let summary = TelemetryAnalytics.summarize(runs: runs, window: .hour1)
        #expect(summary.totalRuns == 3)
        #expect(summary.errorCount == 1)

        let cleanupOnRun = try #require(runs.first { $0.source == "app" && $0.llmMs != nil })
        #expect(cleanupOnRun.success == true)
        #expect(!cleanupOnRun.llmProvider.isEmpty)
        #expect(cleanupOnRun.memoryMode == "remote")

        let cleanupOffRun = try #require(runs.first { $0.source == "app" && $0.llmMs == nil })
        #expect(cleanupOffRun.success == true)
        #expect(cleanupOffRun.llmProvider.isEmpty)

        let kbFailRun = try #require(runs.first { $0.source == "keyboard_host" })
        #expect(kbFailRun.success == false)
        #expect(kbFailRun.errorCategory == "asr")
    }

    @MainActor
    @Test func keyboardDirectTelemetryAndHistoryIngestDeduplicateCleanly() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-direct-perf-\(UUID().uuidString)")
        let sharedDir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-direct-shared-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: sharedDir)
        }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: sharedDir, withIntermediateDirectories: true)

        let channel = DictationChannel(directory: sharedDir, name: "test.kb.perf.\(UUID().uuidString)")
        #expect(channel.isDiagnosticsEnabled() == true)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )
        DiagnosticsLog.shared.clearTelemetryRuns()

        let okID = UUID()
        let okRun = DiagnosticsStore.TelemetryRun(
            id: okID,
            source: "keyboard_direct",
            stage: "utterance",
            speechProvider: "soniox",
            llmProvider: "openai",
            audioDurationMs: 2500,
            totalMs: 680,
            asrMs: 320,
            llmMs: 360,
            success: true,
            memoryMode: "remote"
        )
        channel.recordKeyboardTelemetryRun(okRun)
        channel.appendPendingHistory(PendingKeyboardHistoryItem(
            id: okID,
            date: Date(),
            feature: .transcribe,
            speech: "um test keyboard",
            result: "Test keyboard.",
            seconds: 2.5,
            totalMs: 680,
            asrMs: 320,
            llmMs: 360,
            speechProvider: "soniox",
            llmProvider: "openai",
            memoryMode: "remote"
        ))

        let failID = UUID()
        let failRun = DiagnosticsStore.TelemetryRun(
            id: failID,
            source: "keyboard_direct",
            stage: "utterance",
            speechProvider: "soniox",
            totalMs: 410,
            success: false,
            errorCategory: "asr",
            memoryMode: "remote"
        )
        channel.recordKeyboardTelemetryRun(failRun)
        channel.appendPendingHistory(PendingKeyboardHistoryItem(
            id: failID,
            date: Date(),
            feature: .transcribe,
            speech: "",
            result: "",
            warning: "Network lost",
            seconds: 1.5,
            failedError: "Network lost",
            totalMs: 410,
            speechProvider: "soniox",
            errorCategory: "asr",
            memoryMode: "remote"
        ))

        model.ingestPendingKeyboardHistory()
        let summary = model.telemetrySummary(for: .hour1)
        #expect(summary.totalRuns == 2)
        #expect(summary.errorCount == 1)
        let sonioxRow = summary.providerBreakdown.first { $0.role == "speech" && $0.provider == "soniox" }
        #expect(sonioxRow?.count == 2)
        let importedHistory = model.history.first { $0.id == okID }
        #expect(importedHistory?.metrics?.totalMs == 680)
    }

    @Test func backgroundJetsamSentinelRoundTrips() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-jetsam-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let recorder = VoxtCrashRecorder(directory: dir)
        recorder.markBackgroundResidency(
            dictationActive: true,
            loadedModels: "Qwen3-ASR 1.7B (ANE)",
            residentMB: 2180.5,
            memoryMode: "single_asr",
            idleUnloadSec: 300
        )
        let recovered = recorder.consumeInterruptedBackgroundResidency()
        #expect(recovered?.dictationActive == true)
        #expect(recovered?.loadedModels == "Qwen3-ASR 1.7B (ANE)")
        #expect(recovered?.residentMB == 2180.5)
        #expect(recovered?.memoryMode == "single_asr")
        #expect(recovered?.idleUnloadSec == 300)
        // Consumed once only.
        #expect(recorder.consumeInterruptedBackgroundResidency() == nil)
    }

    @Test func breakdownPersistsInSQLiteAndMigratesCleanly() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-breakdown-db-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try DiagnosticsStore(url: dir.appendingPathComponent("diag.sqlite"))
        let bd = PerformanceStageBreakdown(
            pathKind: .remote,
            dspEngine: "swift_hpf_norm",
            dspMs: 8,
            asrMs: 7600,
            llmMs: 2000,
            asrSubStages: [
                .init(kind: .encode, ms: 42),
                .init(kind: .asrConnect, ms: 185),
                .init(kind: .asrUpload, ms: 310),
                .init(kind: .asrServerWait, ms: 6900),
                .init(kind: .asrReceive, ms: 163),
            ],
            llmSubStages: [
                .init(kind: .llmConnect, ms: 0, state: "reused"),
                .init(kind: .llmFirstToken, ms: 640),
                .init(kind: .llmStream, ms: 1360),
            ],
            uploadBytes: 49_152,
            audioCodec: "M4A",
            asrConnectionReused: false,
            llmConnectionReused: true
        )
        store.recordTelemetryRun(.init(
            stage: "utterance",
            speechProvider: "moss-transcribe-diarize-pro",
            llmProvider: "gpt-5.4-mini",
            totalMs: 9608,
            dspMs: 8,
            asrMs: 7600,
            llmMs: 2000,
            success: true,
            breakdown: bd
        ))
        let loaded = store.queryTelemetryRuns()
        #expect(loaded.count == 1)
        #expect(loaded[0].breakdown == bd)
        #expect(loaded[0].dspMs == 8)
    }

    @Test func aggregateBreakdownSupportsAvgAndArbitraryPercentilesWhileCountsStayInvariant() {
        let now = Date()
        var runs: [DiagnosticsStore.TelemetryRun] = []
        for i in 1...10 {
            let asrWait = i * 100
            let llmStream = i * 50
            let bd = PerformanceStageBreakdown(
                pathKind: .remote,
                dspEngine: "swift_hpf_norm",
                dspMs: 8,
                asrMs: asrWait + 100,
                llmMs: llmStream + 100,
                asrSubStages: [
                    .init(kind: .encode, ms: 20),
                    .init(kind: .asrConnect, ms: i <= 8 ? 0 : 100, state: i <= 8 ? "reused" : nil),
                    .init(kind: .asrUpload, ms: 50),
                    .init(kind: .asrServerWait, ms: asrWait),
                    .init(kind: .asrReceive, ms: 30),
                ],
                llmSubStages: [
                    .init(kind: .llmConnect, ms: 0, state: "reused"),
                    .init(kind: .llmFirstToken, ms: 100),
                    .init(kind: .llmStream, ms: llmStream),
                ],
                asrConnectionReused: i <= 8,
                llmConnectionReused: true
            )
            runs.append(.init(
                timestamp: now.addingTimeInterval(Double(-i * 60)),
                stage: "utterance",
                speechProvider: "moss",
                llmProvider: "openai",
                totalMs: 8 + asrWait + 100 + llmStream + 100,
                dspMs: 8,
                asrMs: asrWait + 100,
                llmMs: llmStream + 100,
                success: i != 10,
                errorCategory: i == 10 ? "asr" : nil,
                breakdown: bd
            ))
        }
        // Add one local ANE run to prove remote/local partitioning.
        runs.append(.init(
            timestamp: now.addingTimeInterval(-30),
            stage: "utterance",
            speechProvider: "Qwen3-ASR 0.6B",
            llmProvider: "Qwen3-4B",
            totalMs: 2400,
            dspMs: 18,
            asrMs: 580,
            llmMs: 1800,
            success: true,
            modelLoadMs: 380,
            wasColdLoad: true,
            breakdown: PerformanceStageBreakdown(
                pathKind: .local,
                dspEngine: "go_rnnoise",
                dspMs: 18,
                asrMs: 580,
                llmMs: 1800,
                asrSubStages: [
                    .init(kind: .asrLoad, ms: 0, state: "warm"),
                    .init(kind: .asrAcousticEncode, ms: 210),
                    .init(kind: .asrPrefill, ms: 110),
                    .init(kind: .asrDecode, ms: 260),
                ],
                llmSubStages: [
                    .init(kind: .llmSwapLoad, ms: 410),
                    .init(kind: .llmPrefill, ms: 320),
                    .init(kind: .llmDecode, ms: 1070),
                ],
                asrColdLoad: true,
                llmSwapLoad: true,
                tokPerSec: 28.4
            )
        ))

        let avgRemote = TelemetryAnalytics.aggregateBreakdown(runs: runs, window: .hour1, pathKind: .remote, stat: .avg, now: now)
        let p50Remote = TelemetryAnalytics.aggregateBreakdown(runs: runs, window: .hour1, pathKind: .remote, stat: .percentile(50), now: now)
        let p83Remote = TelemetryAnalytics.aggregateBreakdown(runs: runs, window: .hour1, pathKind: .remote, stat: .percentile(83), now: now)
        let p99Remote = TelemetryAnalytics.aggregateBreakdown(runs: runs, window: .hour1, pathKind: .remote, stat: .percentile(99), now: now)
        let localAgg = TelemetryAnalytics.aggregateBreakdown(runs: runs, window: .hour1, pathKind: .local, stat: .percentile(50), now: now)

        #expect(avgRemote?.runCount == 10)
        #expect(p50Remote?.runCount == 10)
        #expect(p83Remote?.runCount == 10)
        #expect(p99Remote?.runCount == 10)
        #expect(avgRemote?.errorCount == 1)
        #expect(p99Remote?.errorCount == 1)
        #expect(avgRemote?.breakdown.asrSubStages.first(where: { $0.kind == .asrServerWait })?.ms == 550)
        let p50Wait = p50Remote?.breakdown.asrSubStages.first(where: { $0.kind == .asrServerWait })?.ms ?? 0
        let p83Wait = p83Remote?.breakdown.asrSubStages.first(where: { $0.kind == .asrServerWait })?.ms ?? 0
        let p99Wait = p99Remote?.breakdown.asrSubStages.first(where: { $0.kind == .asrServerWait })?.ms ?? 0
        #expect(p50Wait < p83Wait && p83Wait <= p99Wait)
        #expect(p99Wait == 991)
        #expect(localAgg?.runCount == 1)
        #expect(localAgg?.coldLoadCount == 1)
        #expect(localAgg?.swapLoadCount == 1)
        #expect(localAgg?.breakdown.dspEngine == "go_rnnoise")
    }

    @MainActor
    @Test func pendingKeyboardItemPreservesDSPAndBreakdownIntoHistoryAndTelemetry() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-bd-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let groupDir = dir.appendingPathComponent("group")
        try FileManager.default.createDirectory(at: groupDir, withIntermediateDirectories: true)

        let channel = DictationChannel(directory: groupDir, name: "group.voxt.kb.bd")
        let bd = PerformanceStageBreakdown(
            pathKind: .remote,
            dspEngine: "swift_hpf_norm",
            dspMs: 8,
            asrMs: 7600,
            llmMs: 2000,
            asrSubStages: [.init(kind: .asrServerWait, ms: 6900)],
            llmSubStages: [.init(kind: .llmFirstToken, ms: 640)],
            uploadBytes: 49_152,
            audioCodec: "M4A"
        )
        let item = PendingKeyboardHistoryItem(
            date: Date(),
            feature: .transcribe,
            speech: "hello",
            result: "Hello.",
            seconds: 2.0,
            totalMs: 9608,
            dspMs: 8,
            asrMs: 7600,
            llmMs: 2000,
            speechProvider: "moss",
            llmProvider: "openai",
            speechModel: "moss-transcribe-diarize-pro",
            llmModel: "gpt-5.4-mini",
            breakdown: bd
        )
        let data = try JSONEncoder().encode(item)
        let roundTripped = try JSONDecoder().decode(PendingKeyboardHistoryItem.self, from: data)
        #expect(roundTripped.dspMs == 8)
        #expect(roundTripped.breakdown == bd)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )
        DiagnosticsLog.shared.clearTelemetryRuns()
        channel.appendPendingHistory(roundTripped, pcm16: nil)
        model.ingestPendingKeyboardHistory()
        let imported = try #require(model.history.first { $0.id == item.id })
        #expect(imported.metrics?.dspMs == 8)
        #expect(imported.metrics?.breakdown == bd)
        let recordedRun = try #require(model.telemetryRuns(for: .hour1).first { $0.id == item.id })
        #expect(recordedRun.dspMs == 8)
        #expect(recordedRun.breakdown == bd)
    }

    @Test func providerBreakdownComputesAccurateP50AndP95() throws {
        let now = Date()
        let runs: [DiagnosticsStore.TelemetryRun] = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000].map { ms in
            DiagnosticsStore.TelemetryRun(
                timestamp: now.addingTimeInterval(-60),
                source: "keyboard_direct",
                stage: "utterance",
                speechProvider: "moss",
                llmProvider: "openai",
                totalMs: ms + 200,
                asrMs: ms,
                llmMs: 200,
                success: true,
                memoryMode: "remote"
            )
        }
        let summary = TelemetryAnalytics.summarize(runs: runs, window: .hour1, now: now)
        let speech = try #require(summary.providerBreakdown.first { $0.role == "speech" && $0.provider == "moss" })
        #expect(speech.avgMs == 550)
        #expect(speech.p50Ms == 600)
        #expect(speech.p95Ms == 1000)
        let llm = try #require(summary.providerBreakdown.first { $0.role == "language" && $0.provider == "openai" })
        #expect(llm.p50Ms == 200)
        #expect(llm.p95Ms == 200)
    }

    @Test func energyDeltaAndSummaryAggregateMillijoulesSafely() throws {
        #expect(TelemetryAnalytics.energyDeltaMJ(start: 100, end: 145) == 45)
        #expect(TelemetryAnalytics.energyDeltaMJ(start: 200, end: 180) == 0)
        #expect(TelemetryAnalytics.energyDeltaMJ(start: nil, end: 120) == nil)
        #expect(TelemetryAnalytics.energyDeltaMJ(start: 120, end: nil) == nil)

        let now = Date()
        let runs: [DiagnosticsStore.TelemetryRun] = [
            .init(timestamp: now.addingTimeInterval(-60), stage: "utterance", speechProvider: "Soniox", totalMs: 500, success: true, batteryDeltaPct: 1.0, batteryCharging: false, energyMJ: 120),
            .init(timestamp: now.addingTimeInterval(-120), stage: "utterance", speechProvider: "Soniox", totalMs: 600, success: true, batteryDeltaPct: 0.0, batteryCharging: false, energyMJ: 280),
            .init(timestamp: now.addingTimeInterval(-180), stage: "utterance", speechProvider: "Soniox", totalMs: 700, success: true, energyMJ: nil),
            .init(timestamp: now.addingTimeInterval(-240), stage: "utterance", speechProvider: "Soniox", totalMs: 800, success: true, energyMJ: -50),
        ]
        let summary = TelemetryAnalytics.summarize(runs: runs, window: .hour1, now: now)
        #expect(summary.totalEnergyMJ == 400)
        #expect(summary.avgEnergyMJ == 200)
        #expect(summary.energySampleCount == 2)
        #expect(summary.totalUnpluggedBatteryDrainPct == 1.0)
    }

    @MainActor @Test func pendingKeyboardItemRoundTripsEnergyMJAndForwardsToTelemetry() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-energy-fwd-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let groupDir = dir.appendingPathComponent("group")
        try FileManager.default.createDirectory(at: groupDir, withIntermediateDirectories: true)
        let channel = DictationChannel(directory: groupDir, name: "group.voxt.energy.fwd")

        let item = PendingKeyboardHistoryItem(
            date: Date(),
            feature: .transcribe,
            speech: "测试",
            result: "测试。",
            totalMs: 420,
            energyMJ: 315
        )
        let encoded = try JSONEncoder().encode(item)
        let decoded = try JSONDecoder().decode(PendingKeyboardHistoryItem.self, from: encoded)
        #expect(decoded.energyMJ == 315)

        // Legacy payload without energyMJ decodes cleanly as nil.
        let legacyObj: [String: Any] = [
            "id": UUID().uuidString,
            "date": Date().timeIntervalSinceReferenceDate,
            "feature": "transcribe",
            "speech": "旧数据",
            "result": "旧数据。",
        ]
        let legacyData = try JSONSerialization.data(withJSONObject: legacyObj)
        let legacyDecoded = try JSONDecoder().decode(PendingKeyboardHistoryItem.self, from: legacyData)
        #expect(legacyDecoded.energyMJ == nil)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: channel,
            microphoneAllowed: { true }
        )
        DiagnosticsLog.shared.clearTelemetryRuns()
        channel.appendPendingHistory(decoded, pcm16: nil)
        model.ingestPendingKeyboardHistory()
        let recorded = try #require(model.telemetryRuns(for: .hour1).first { $0.id == item.id })
        #expect(recorded.energyMJ == 315)
    }

    @Test func developerTelemetryEnergySummaryRowFormatsEnergyFallbackAndEmpty() {
        let now = Date()
        let base: (Int, Int?, Int, Double) -> TelemetrySummary = { total, avg, count, drain in
            TelemetrySummary(
                window: .hour24,
                generatedAt: now,
                totalRuns: max(count, 1),
                successCount: max(count, 1),
                errorCount: 0,
                errorRate: 0,
                avgTotalMs: 500,
                p50TotalMs: 500,
                p95TotalMs: 900,
                avgDspMs: nil,
                avgAsrMs: nil,
                avgLlmMs: nil,
                totalUnpluggedBatteryDrainPct: drain,
                totalEnergyMJ: total,
                avgEnergyMJ: avg,
                energySampleCount: count,
                maxPeakMB: nil,
                thermalCounts: [:],
                avgModelLoadMs: nil,
                coldLoadCount: 0,
                utteranceGapCounts: [:],
                stageBreakdown: [],
                providerBreakdown: [],
                buckets: []
            )
        }
        let loc: (String) -> String = { $0 }
        let avgLoc: (Int) -> String = { " (avg \($0) mJ / run)" }

        let jouleRow = DeveloperTelemetryView.energySummaryRow(for: base(1100, 26, 42, 5.0), localize: loc, localizeAvgMJ: avgLoc)
        #expect(jouleRow?.kind == .energyMJ)
        #expect(jouleRow?.title == "Energy")
        #expect(jouleRow?.value == "1.1 J (avg 26 mJ / run)")

        let mjRow = DeveloperTelemetryView.energySummaryRow(for: base(420, 140, 3, 0), localize: loc, localizeAvgMJ: avgLoc)
        #expect(mjRow?.kind == .energyMJ)
        #expect(mjRow?.value == "420 mJ (avg 140 mJ / run)")

        let legacyRow = DeveloperTelemetryView.energySummaryRow(for: base(0, nil, 0, 5.0), localize: loc, localizeAvgMJ: avgLoc)
        #expect(legacyRow?.kind == .unpluggedBatteryDrain)
        #expect(legacyRow?.title == "Unplugged battery drain")
        #expect(legacyRow?.value == "5%")

        let emptyRow = DeveloperTelemetryView.energySummaryRow(for: base(0, nil, 0, 0), localize: loc, localizeAvgMJ: avgLoc)
        #expect(emptyRow == nil)
    }
}
