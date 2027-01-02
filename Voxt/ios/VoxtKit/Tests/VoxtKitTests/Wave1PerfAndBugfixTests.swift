import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized)
struct Wave1PerfAndBugfixTests {
    // MARK: - 1. P0 Model Routing & State Truth

    @Test @MainActor
    func switchingFrom17BANEToAppleSpeechResetsLocalModel() {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })
        app.settings.speech.engine = .onDevice
        app.settings.speech.localModel = .qwen3ASR17BANE
        #expect(app.settings.speech.effectiveLocalModel == .qwen3ASR17BANE)

        app.activateLocalSpeech(.onDevice)
        #expect(app.settings.speech.engine == .onDevice)
        #expect(app.settings.speech.localModel == .appleSpeech)
    }

    @Test @MainActor
    func activatingCloudLLMWithLocalASRAllowsCloudCleanup() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })
        app.settings.speech.engine = .local
        app.settings.speech.localRecognition = .qwen3_06B
        app.settings.speech.localCleanup = true
        let entry = try #require(AIProviderCatalog.entry(id: "openai"))
        let account = app.createProviderAccount(for: entry, label: "Work OpenAI", apiKey: "sk-test").account

        app.activateLanguageModel(account: account, model: "gpt-4.1-mini")
        #expect(app.settings.speech.engine == .local)
        #expect(app.settings.speech.localCleanup == false)
        #expect(app.settings.speech.useCloudCleanupWithLocalASR == true)
        #expect(app.settings.transcribe.cleanup == true)

        // LocalSwitchCore must pass through to base.process when explicitly opted into cloud cleanup with local ASR.
        let prevFactory = LocalEngines.factory
        LocalEngines.factory = nil
        defer { LocalEngines.factory = prevFactory }
        let routing = RoutingCore()
        let snapshot = app.settings
        let routed = LocalSwitchCore(base: routing, settings: { snapshot })
        let req = ProcessRequest(
            task: "transcribe",
            text: "hello world",
            mainLanguage: "en",
            feature: CoreFeature(cleanup: true),
            provider: CoreProvider(preset: "openai")
        )
        let res = try await routed.process(req)
        #expect(res.text == "remote")
        #expect(routing.calls == ["process"])

        // Legacy `localCleanup == false && useCloudCleanupWithLocalASR == false` MUST stay strictly local (raw_only).
        var rawOnly = app.settings
        rawOnly.speech.localCleanup = false
        rawOnly.speech.useCloudCleanupWithLocalASR = false
        await #expect(throws: LocalEngineError.notInThisBuild) {
            try await LocalSwitchCore.$speech.withValue(rawOnly.speech) {
                try await routed.process(req)
            }
        }

        // When localCleanup == true, LocalSwitchCore MUST stay strictly local (no silent cloud fallback).
        var strictLocal = app.settings
        strictLocal.speech.localCleanup = true
        await #expect(throws: LocalEngineError.notInThisBuild) {
            try await LocalSwitchCore.$speech.withValue(strictLocal.speech) {
                try await routed.process(req)
            }
        }
    }

    @Test func settingsSearchFindsAppleSpeechAndLocalANE() {
        #expect(SettingsView.showsAISection(query: "Apple Speech"))
        #expect(SettingsView.showsAISection(query: "On-Device ANE"))
        #expect(SettingsView.showsAISection(query: "ane"))
    }

    @Test @MainActor
    func setupURLCannotBypassLockedMDMPolicyOrSpoofOrganization() {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })

        let mdm = VoxtProvisioningProfile(
            organization: "Acme Corp",
            llmModel: "gpt-4.1-mini",
            llmPreset: "openai",
            lockedScopes: ["providers", "languageModel"]
        )
        app.applyProvisioningProfile(mdm, source: "mdm")
        #expect(app.activeManagedOrganization == "Acme Corp")
        #expect(app.isScopeLocked(.importExport))

        let spoof = VoxtProvisioningProfile(
            organization: "Evil Corp",
            llmModel: "claude-sonnet-4-5",
            llmPreset: "anthropic"
        )
        app.applyProvisioningProfile(spoof, source: "setup_url")
        #expect(app.activeManagedOrganization == "Acme Corp")
        #expect(app.settings.languageModel.preset == "openai")
        #expect(app.settings.languageModel.model == "gpt-4.1-mini")
    }

    // MARK: - 2. P0 Keyboard & Escalation Correctness

    @Test @MainActor
    func readyKeyboardPreservesEscalatedNoiseCancelDictationHost() async {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "group.voxt.test.\(UUID().uuidString)")
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, channel: channel, microphoneAllowed: { true })
        app.settings.developer.experimentalInKeyboardMic = true
        app.settings.speech.engine = .remote
        app.settings.speech.preset = "openai"
        app.settings.keyboard.ready = true

        // Simulate noisy-environment escalation from keyboard (`voxt://dictation` with preferHostMic).
        app.keyboardWokenForNoiseCancel = true
        await app.dictation?.activate()
        #expect(app.dictation?.active == true)

        await app.readyKeyboard()
        #expect(app.dictation?.active == true, "readyKeyboard must NOT kill an explicitly escalated noise-cancel DictationHost session")
    }

    // MARK: - 3. Audio, AAC Compression & Diagnostics

    @Test func audioSilenceGateEarlyExitMatchesExactThresholds() {
        #expect(AudioSilenceGate.isDigitalSilence(samples: []))
        #expect(AudioSilenceGate.isDigitalSilence(samples: [Float](repeating: 0, count: 20_000)))
        #expect(AudioSilenceGate.isDigitalSilence(samples: [Float](repeating: 0.0002, count: 20_000)))

        // Single loud sample near start
        var startLoud = [Float](repeating: 0, count: 20_000)
        startLoud[5] = 0.01
        #expect(!AudioSilenceGate.isDigitalSilence(samples: startLoud))

        // Single loud sample in final partial block (past 4096-sample stride)
        var tailLoud = [Float](repeating: 0, count: 20_000)
        tailLoud[19_999] = -0.005
        #expect(!AudioSilenceGate.isDigitalSilence(samples: tailLoud))

        // Peak slightly below threshold, RMS above threshold -> NOT silence
        let highRMS = [Float](repeating: 0.001, count: 20_000)
        #expect(!AudioSilenceGate.isDigitalSilence(samples: highRMS))
    }

    @Test func remoteSpeechEngineCompressesGroqMistralFireworksToM4A() {
        for preset in ["groq", "mistral", "fireworks", "openai", "soniox"] {
            #expect(RemoteSpeechEngine.shouldCompressToM4A(preset: preset, durationSeconds: 20.0))
            #expect(!RemoteSpeechEngine.shouldCompressToM4A(preset: preset, durationSeconds: 5.0))
        }
    }

    @Test func telemetryRunPersistsEnergyMJAcrossSchemaMigration() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try DiagnosticsStore(url: dir.appendingPathComponent("diag.sqlite"))
        let run = DiagnosticsStore.TelemetryRun(
            source: "app",
            stage: "utterance",
            speechProvider: "qwen3-asr-0.6b",
            totalMs: 510,
            success: true,
            energyMJ: 1420
        )
        store.recordTelemetryRun(run)
        let fetched = store.queryTelemetryRuns(since: Date().addingTimeInterval(-60), limit: 10)
        #expect(fetched.count == 1)
        #expect(fetched[0].energyMJ == 1420)
    }

    @Test func diagnosticsExportBundlesTakeLogJSONLWhenEnabled() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let log = DiagnosticsLog(databaseURL: dir.appendingPathComponent("diag.sqlite"))
        log.setConfig(DiagnosticsConfig(enabled: true))
        let docs = dir.appendingPathComponent("Documents", isDirectory: true)
        try FileManager.default.createDirectory(at: docs, withIntermediateDirectories: true)
        let takeLogFile = docs.appendingPathComponent("dictations.jsonl")
        try Data("{\"event\":\"status\",\"energyMJ\":123}\n".utf8).write(to: takeLogFile)

        let zipURL = try log.exportBundle(
            appVersion: "1.0.0",
            speechSummary: "Apple Speech",
            llmSummary: "Off",
            takeLogURL: takeLogFile,
            to: dir
        )
        let zipData = try Data(contentsOf: zipURL)
        #expect(zipData.range(of: Data("dictations.jsonl".utf8)) != nil)
    }

    @Test func appendPendingHistoryArchivesActiveSpoolInPlaceWithoutCopying() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "group.voxt.test.\(UUID().uuidString)")
        let samplePCM = Data(repeating: 0x2A, count: 4096)
        channel.beginActiveInKeyboardSpool(
            metadata: InterruptedInKeyboardRecording(
                feature: .transcribe,
                documentID: nil,
                startedAt: Date(),
                interruptedAt: Date(),
                liveTranscript: ""
            )
        )
        channel.appendActiveInKeyboardSpool(samplePCM)
        channel.flushActiveInKeyboardSpool()

        let item = PendingKeyboardHistoryItem(
            date: Date(),
            feature: .transcribe,
            speech: "hello",
            result: "Hello.",
            seconds: 0.13
        )
        channel.appendPendingHistory(item, pcm16: nil, archiveActiveSpool: true)
        let drained = channel.drainPendingHistory()
        #expect(drained.count == 1)
        #expect(drained[0].item.id == item.id)
        #expect(drained[0].pcm16 == samplePCM)
    }
}
