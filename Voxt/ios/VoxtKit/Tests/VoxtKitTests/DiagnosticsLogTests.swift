import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit

@Suite("Debug Diagnostics Logging")
struct DiagnosticsLogTests {
    @Test func disabledLoggerRecordsNothingAndDisablingClearsBuffer() {
        let defaults = DiagnosticsConfig()
        #expect(defaults.enabled == true)
        #expect(defaults.includeTextContent == false)
        #expect(defaults.includePrompts == false)
        #expect(defaults.includeAudioDiagnostics == false)
        #expect(defaults.hasSensitiveCapture == false)

        let log = DiagnosticsLog(maxEvents: 50)
        log.setConfig(DiagnosticsConfig(enabled: false))
        log.record(.session, "session.start", fields: ["feature": "transcribe"])
        log.recordTelemetryRun(.init(stage: "dictation", speechProvider: "onDevice", totalMs: 420, success: true))
        #expect(log.events().isEmpty)
        #expect(log.queryTelemetryRuns().isEmpty)

        log.setConfig(DiagnosticsConfig(enabled: true))
        log.record(.session, "session.start", fields: ["feature": "transcribe"])
        log.recordTelemetryRun(.init(stage: "dictation", speechProvider: "onDevice", totalMs: 420, success: true))
        #expect(log.events().count == 1)
        #expect(log.queryTelemetryRuns().count == 1)

        // Turning diagnostics off clears both events and telemetry immediately.
        log.setConfig(DiagnosticsConfig(enabled: false))
        #expect(log.events().isEmpty)
        #expect(log.queryTelemetryRuns().isEmpty)

        // Manual clear purges both events and telemetry together.
        log.setConfig(DiagnosticsConfig(enabled: true))
        log.record(.session, "session.start", fields: ["feature": "transcribe"])
        log.recordTelemetryRun(.init(stage: "dictation", speechProvider: "onDevice", totalMs: 500, success: true))
        #expect(log.events().count == 1)
        #expect(log.queryTelemetryRuns().count == 1)
        log.clear()
        #expect(log.events().isEmpty)
        #expect(log.queryTelemetryRuns().isEmpty)
    }

    @Test func defaultModeRedactsTextPromptsAndAlwaysRedactsSecrets() {
        let log = DiagnosticsLog(maxEvents: 50)
        log.setConfig(DiagnosticsConfig(
            enabled: true,
            includeTextContent: false,
            includePrompts: false,
            includeAudioDiagnostics: false
        ))

        log.record(.llm, "llm.done", durationMs: 320, fields: [
            "speech": "Secret spoken text",
            "result": "Secret polished output",
            "prompt": "My custom prompt rule",
            "apiKey": "sk-super-secret-123456",
            "authHeader": "Bearer tok_secret_xyz",
            "preset": "openai",
        ])

        let event = try! #require(log.events().first)
        #expect(event.durationMs == 320)
        #expect(event.fields["preset"] == "openai")
        #expect(event.fields["speech"] == "<redacted len=18>")
        #expect(event.fields["result"] == "<redacted len=22>")
        #expect(event.fields["prompt"] == "<redacted len=21>")
        #expect(event.fields["apiKey"] == "[REDACTED]")
        #expect(event.fields["authHeader"] == "[REDACTED]")

        let report = log.exportReport(
            appVersion: "2.0.0 (37)",
            osVersion: "iOS 27.0",
            speechEngine: "onDevice",
            llmPreset: "openai"
        )
        #expect(!report.contains("Secret spoken text"))
        #expect(!report.contains("Secret polished output"))
        #expect(!report.contains("My custom prompt rule"))
        #expect(!report.contains("sk-super-secret"))
        #expect(!report.contains("tok_secret_xyz"))
        #expect(report.contains("2.0.0 (37)"))
        #expect(report.contains("llm.done"))
    }

    @Test func optInTextAndPromptFlagsIncludeContentWhileStillRedactingSecrets() {
        let log = DiagnosticsLog(maxEvents: 50)
        log.setConfig(DiagnosticsConfig(
            enabled: true,
            includeTextContent: true,
            includePrompts: true,
            includeAudioDiagnostics: false
        ))

        log.record(.llm, "llm.done", durationMs: 180, fields: [
            "speech": "hello world",
            "result": "Hello, world.",
            "prompt": "keep casual",
            "key": "sk-never-leak-me",
        ])

        let event = try! #require(log.events().first)
        #expect(event.fields["speech"] == "hello world")
        #expect(event.fields["result"] == "Hello, world.")
        #expect(event.fields["prompt"] == "keep casual")
        #expect(event.fields["key"] == "[REDACTED]")
    }

    @Test func ringBufferCapsAtMaxEventsKeepingNewest() {
        let log = DiagnosticsLog(maxEvents: 5)
        log.setConfig(DiagnosticsConfig(enabled: true))
        for i in 1...8 {
            log.record(.audio, "tick.\(i)")
        }
        let names = log.events().map(\.name)
        #expect(names == ["tick.4", "tick.5", "tick.6", "tick.7", "tick.8"])
    }

    @MainActor
    @Test func voiceSessionEmitsStructuredPipelineEventsWhenDiagnosticsEnabled() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-diag-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let log = DiagnosticsLog(maxEvents: 100)
        log.setConfig(DiagnosticsConfig(enabled: true, includeTextContent: false, includePrompts: false))

        let core = FakeCore()
        core.answer = ProcessResult(text: "Polished text", latencyMillis: 45)
        let recorder = FakeRecorder()
        recorder.seconds = 1.2
        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in FakeSpeech("raw spoken words") },
            microphoneAllowed: { true }
        )
        env.diagnostics = log

        let session = VoiceSession(environment: env) { AppSettings() }
        await session.start()
        session.stop()
        for _ in 0..<80 where session.state != .done {
            try? await Task.sleep(for: .milliseconds(15))
        }
        #expect(session.state == .done)

        let names = Set(log.events().map(\.name))
        #expect(names.contains("session.start"))
        #expect(names.contains("session.stop"))
        #expect(names.contains("audio.capture"))
        #expect(names.contains("audio.dsp"))
        #expect(names.contains("asr.done"))
        #expect(names.contains("llm.done"))
        #expect(names.contains("session.summary"))

        let report = log.exportReport(appVersion: "2.0.0 (37)", osVersion: "iOS", speechEngine: "onDevice", llmPreset: "openai")
        #expect(!report.contains("raw spoken words"), "default diagnostics mode must never leak transcript text")
        #expect(!report.contains("Polished text"), "default diagnostics mode must never leak cleaned text")
    }

    @Test func analyzeRawAudioAndAudioCleanReportFormatDiagnosticFields() {
        // 1 s quiet lead + 1 s whispered speech (~ -35 dBFS) at 16 kHz
        let n = 16_000
        var samples = [Float](repeating: 0, count: n * 2)
        for i in 0..<(n * 2) {
            samples[i] = 0.001 * sin(Float(i) * 0.13) // ~ -63 dBFS floor
        }
        for i in n..<(n * 2) {
            samples[i] += 0.015 * sin(Float(i) * 0.09) // ~ -39 dBFS quiet speech
        }
        let capture = DiagnosticsLog.analyzeRawAudio(samples, sampleRate: 16_000)
        #expect(capture["durMs"] == "2000")
        #expect(capture["p10FloorDB"] != nil)
        #expect(capture["p90SpeechDB"] != nil)
        #expect(capture["estSNRDB"] != nil)
        #expect(capture["silencePct"] != nil)
        #expect(capture["clipped"] == "0")

        let rep = AudioCleanReport(
            highPassHz: 95,
            preFloorDB: -28.0,
            preSpeechDB: -22.0,
            preSNRDB: 6.0,
            floorDB: -36.5,
            speechDB: -24.0,
            postSNRDB: 12.5,
            peakDB: -8.0,
            gainDB: 1.5,
            maxUpGainDB: 1.5,
            gainCapReason: "residualNoiseCap",
            limited: 2,
            clipped: 0,
            denoiseWetMix: 0.50,
            denoiseBypassed: false,
            denoiseTrigger: "floor+snr",
            vadSidechain: true,
            vadSuppressed: false,
            processMs: 42.3,
            audioMs: 2000,
            rtf: 0.021,
            activeSpeechRatio: 0.48,
            streaming: true
        )
        let fields = rep.diagnosticFields(path: "stream")
        #expect(fields["path"] == "stream")
        #expect(fields["preFloorDB"] == "-28.0")
        #expect(fields["postFloorDB"] == "-36.5")
        #expect(fields["noiseDropDB"] == "+8.5")
        #expect(fields["snrGainDB"] == "+6.5")
        #expect(fields["trigger"] == "floor+snr")
        #expect(fields["wetMix"] == "0.50")
        #expect(fields["gainCap"] == "residualNoiseCap")
        #expect(fields["rtf"] == "0.021")
        #expect(fields["activeSpeechPct"] == "48%")
    }

    @Test func optInAudioComparisonSnapshotsAreGatedAndPurgedOnClearOrDisable() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-audio-cmp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let log = DiagnosticsLog(maxEvents: 20, audioComparisonDir: dir)
        let samples = [Float](repeating: 0.1, count: 1600)

        // Default off: never writes audio files.
        log.setConfig(DiagnosticsConfig(enabled: true, includeAudioDiagnostics: false))
        log.saveRawAudioSnapshot(samples: samples)
        #expect(log.latestAudioComparison() == nil)

        // Opt-in enabled: writes raw and cleaned WAVs.
        log.setConfig(DiagnosticsConfig(enabled: true, includeAudioDiagnostics: true))
        log.saveRawAudioSnapshot(samples: samples)
        log.saveCleanedAudioSnapshot(samples: samples)
        let cmp = log.latestAudioComparison()
        #expect(cmp != nil)
        #expect(cmp?.cleanedURL != nil)
        #expect(FileManager.default.fileExists(atPath: cmp!.rawURL.path))
        #expect(FileManager.default.fileExists(atPath: cmp!.cleanedURL!.path))

        // Disabling audio diagnostics immediately purges files from disk.
        log.setConfig(DiagnosticsConfig(enabled: true, includeAudioDiagnostics: false))
        #expect(log.latestAudioComparison() == nil)
        #expect(!FileManager.default.fileExists(atPath: cmp!.rawURL.path))
    }

    @Test func sqliteBackedDiagnosticsSurvivesRestartRedactsSecretsAndQueriesByTimeRange() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-diag-sqlite-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("diagnostics.sqlite")

        let now = Date()
        let log1 = DiagnosticsLog(maxEvents: 50, audioComparisonDir: dir, databaseURL: dbURL)
        log1.setConfig(DiagnosticsConfig(enabled: true, includeTextContent: false, includePrompts: false))
        log1.record(.audio, "audio.interruption", fields: ["phase": "began", "wasHeld": "true"], timestamp: now.addingTimeInterval(-600))
        log1.record(.asr, "asr.request", durationMs: 420, fields: ["apiKey": "dummy-test-key-value", "speech": "private text", "preset": "custom"], timestamp: now.addingTimeInterval(-60))
        log1.record(.keyboard, "kb.wake_app", fields: ["reason": "host_expired"], timestamp: now)
        #expect(FileManager.default.fileExists(atPath: dbURL.path))
        #expect(log1.count == 3)

        // Simulate app eviction/restart: a fresh DiagnosticsLog reading the same SQLite WAL must recover all 3 events.
        let log2 = DiagnosticsLog(maxEvents: 50, audioComparisonDir: dir, databaseURL: dbURL)
        log2.setConfig(DiagnosticsConfig(enabled: true))
        let all = log2.events()
        #expect(all.count == 3)
        #expect(all[1].fields["apiKey"] == "[REDACTED]")
        #expect(all[1].fields["speech"] == "<redacted len=12>")
        #expect(all[1].durationMs == 420)

        let recent = log2.filteredEvents(in: .last5Minutes, now: now)
        #expect(recent.count == 2)
        #expect(recent.map(\.name) == ["asr.request", "kb.wake_app"])

        // Exported report & ZIP bundle must read persisted SQLite events (not empty in-memory buffer).
        let reportText = log2.exportReport(
            appVersion: "1.0.0 (95)",
            osVersion: "iOS 27",
            speechEngine: "Qwen3-ASR 1.7B (ANE)",
            llmPreset: "openai",
            timeRange: .last5Minutes,
            now: now
        )
        #expect(reportText.contains("Events (2):"))
        #expect(reportText.contains("asr.request (420ms)"))
        #expect(reportText.contains("kb.wake_app"))

        let exportDir = dir.appendingPathComponent("bundle", isDirectory: true)
        let zipURL = try log2.exportBundle(
            appVersion: "1.0.0 (95)",
            osVersion: "iOS 27",
            speechSummary: "Qwen3-ASR 1.7B (ANE)",
            llmSummary: "openai",
            timeRange: .last5Minutes,
            preferZip: true,
            now: now,
            to: exportDir
        )
        let bundledReport = String(decoding: try Data(contentsOf: zipURL), as: UTF8.self)
        #expect(bundledReport.contains("Events (2):"))
        #expect(bundledReport.contains("asr.request (420ms)"))

        log2.clear()
        #expect(log2.count == 0)
        #expect(log2.events().isEmpty)
    }

    @Test func keyboardChannelDiagnosticsPersistInSharedSQLiteWALAndClearCleanly() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-diag-sqlite-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let ch = DictationChannel(directory: dir, name: "test.diag.wal.\(UUID().uuidString)")
        try ch.setDiagnosticsEnabled(true)

        for i in 0..<25 {
            ch.appendKeyboardDiagnostic(event: "kb.press", detail: "seq=\(i) hostAlive=false")
        }
        #expect(FileManager.default.fileExists(atPath: ch.diagnosticsDatabaseURL.path))
        let entries = ch.keyboardDiagnostics()
        #expect(entries.count == 25)
        #expect(entries.first?.detail == "seq=0 hostAlive=false")
        #expect(entries.last?.detail == "seq=24 hostAlive=false")

        ch.clearKeyboardDiagnostics()
        #expect(ch.keyboardDiagnostics().isEmpty)
    }

    @Test func analyzeRawAudioFlagsZeroGatedCaptureAndPassesCleanSpeech() {
        let sr = 16_000
        // 1. Clean speech with natural low ambient floor (-48 dBFS) and 40 ms brief quiet pauses -> NOT zeroGated.
        var clean = [Float](repeating: 0, count: sr * 2)
        for i in 0..<clean.count {
            let t = Double(i) / Double(sr)
            let floor: Float = 0.004 * Float(sin(2 * Double.pi * 60 * t))
            let inPause = (i >= sr / 2 && i < sr / 2 + sr / 25) // 40 ms pause
            clean[i] = inPause ? floor : floor + 0.15 * Float(sin(2 * Double.pi * 240 * t))
        }
        let cleanStats = DiagnosticsLog.analyzeRawAudio(clean, sampleRate: sr)
        #expect(cleanStats["exactZeroPct"] != nil)
        #expect(cleanStats["maxZeroRunMs"] == "0")
        #expect(!(cleanStats["warn"]?.contains("zeroGated") ?? false))

        // 2. Normal quiet mic with scattered near-zero samples (25% samples < 1e-4) but NO long zero run -> NOT zeroGated.
        var scattered = [Float](repeating: 0, count: sr * 2)
        for i in 0..<scattered.count {
            scattered[i] = (i % 4 == 0) ? 0.0 : 0.08 * Float(sin(2 * Double.pi * 300 * Double(i) / Double(sr)))
        }
        let scatteredStats = DiagnosticsLog.analyzeRawAudio(scattered, sampleRate: sr)
        #expect(scatteredStats["maxZeroRunMs"] == "0")
        #expect(!(scatteredStats["warn"]?.contains("zeroGated") ?? false))

        // 3. Severely zero-gated capture (AirPods HFP + VPIO + VoiceIsolation: 60% digital zeros, 600 ms run) -> zeroGated.
        var gated = [Float](repeating: 0, count: sr * 2)
        for i in 0..<gated.count {
            let inSpeech = (i >= 0 && i < Int(Double(sr) * 0.4)) || (i >= Int(Double(sr) * 1.0) && i < Int(Double(sr) * 1.4))
            gated[i] = inSpeech ? 0.12 * Float(sin(2 * Double.pi * 220 * Double(i) / Double(sr))) : 0.0
        }
        let gatedStats = DiagnosticsLog.analyzeRawAudio(gated, sampleRate: sr)
        let gatedRun = Int(gatedStats["maxZeroRunMs"] ?? "0") ?? 0
        #expect(gatedRun >= 500)
        #expect(gatedStats["warn"]?.contains("zeroGated") == true)

        // 4. Moderately zero-gated capture (~15% digital zeros, 230 ms contiguous zero run like raw.wav) -> zeroGated.
        var modGated = [Float](repeating: 0, count: sr * 2)
        for i in 0..<modGated.count {
            let inZero = (i >= sr / 2 && i < sr / 2 + Int(Double(sr) * 0.25)) // 250 ms = 12.5%
            modGated[i] = inZero ? 0.0 : 0.12 * Float(sin(2 * Double.pi * 260 * Double(i) / Double(sr)))
        }
        let modStats = DiagnosticsLog.analyzeRawAudio(modGated, sampleRate: sr)
        let modRun = Int(modStats["maxZeroRunMs"] ?? "0") ?? 0
        #expect(modRun >= 200)
        #expect(modStats["warn"]?.contains("zeroGated") == true)
    }
}
