import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

/// Single-source-of-truth & zero-contradiction state evals across the full local-model matrix.
@Suite(.serialized) struct ModelRegistryConsistencyEvalTests {
    private static func uiSourcesURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI")
    }

    // MARK: - Picker & ProvidersHub parity (static guard against duplicate 1.7B & RAM-only visibility)

    @Test func evalSpeechPickerNeverDuplicates17BOrCountsRAMOnly() throws {
        let pickerText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        let providersText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)

        // Must never compute duplicate 1.7B count as `1 + (isQwenANEReady ? 1 : 0) + (localReadiness.asr == .ready ? 1 : 0)`.
        #expect(
            !providersText.contains("(model.isQwenANEReady ? 1 : 0) + (model.localReadiness.asr == .ready ? 1 : 0)"),
            "ProvidersHubView double-counts Qwen3-ASR 1.7B across .localANE and .local"
        )
        #expect(
            !pickerText.contains("let onDeviceCount = 1 + (hasQwen ? 1 : 0) + (offersVoxt ? 1 : 0)"),
            "ActiveSpeechPickerSheet double-counts Qwen3-ASR 1.7B across .localANE and .local"
        )

        // Installed models must be driven by disk state, not vanish when idle-unloaded from RAM.
        #expect(
            !pickerText.contains("private var offersVoxt: Bool { model.localReadiness.asr == .ready || model.settings.speech.engine == .local }"),
            "ActiveSpeechPickerSheet hides installed local models once unloaded from RAM"
        )
    }

    // MARK: - Two-boolean drift: turning cleanup off must prevent 4B preload

    @Test @MainActor func evalTurningTranscribeCleanupOffSuppressesLocalCleanupPreload() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-reg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.reg.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        model.settings.speech.engine = .local
        model.settings.speech.localCleanup = true
        model.settings.speech.localCleanupModel = .qwen3_4B
        model.settings.transcribe.cleanup = false

        // When user explicitly selected Off (raw transcript), preparedSpeech must NOT ask LocalEngines to load 4B.
        #expect(
            model.preparedSpeech.localCleanup == false,
            "Two-boolean drift: transcribe.cleanup == false still leaves preparedSpeech.localCleanup == true (loads 3.3 GB 4B)"
        )
    }

    // MARK: - MDM policy lock covers local-model mutators

    @Test @MainActor func evalMDMLocksBlockLocalModelMutators() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-mdm-local-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.mdm.local.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let managed: [String: Any] = [
            "lockedScopes": ["speechModel", "languageModel"],
        ]
        defaults.set(managed, forKey: "com.apple.configuration.managed")

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        let originalEngine = model.settings.speech.engine
        let originalCleanup = model.settings.speech.localCleanup
        let originalCleanupModel = model.settings.speech.localCleanupModel

        model.chooseLocalCleanup(.qwen35_08B)
        #expect(model.settings.speech.localCleanup == originalCleanup, "MDM .languageModel lock must block chooseLocalCleanup")
        #expect(model.settings.speech.localCleanupModel == originalCleanupModel, "MDM .languageModel lock must block localCleanupModel change")

        model.cleanUpDictation(with: .qwen3_4B)
        #expect(model.settings.speech.localCleanupModel == originalCleanupModel, "MDM .languageModel lock must block cleanUpDictation")

        model.downloadLocalSpeechModel(.qwen3_06B)
        #expect(model.settings.speech.engine == originalEngine, "MDM .speechModel lock must block downloadLocalSpeechModel")
        model.loadLocalSpeechModelIntoRAM(.qwen3_06B)
        #expect(model.settings.speech.engine == originalEngine, "MDM .speechModel lock must block loadLocalSpeechModelIntoRAM")
    }

    // MARK: - iCloud sync protects 1.7B ANE device choice (never clobbered by remote Apple Speech)

    @Test func evalICloudSyncPreservesDevice17BANESelection() {
        var local = AppSettings()
        local.speech.engine = .onDevice
        local.speech.localModel = .qwen3ASR17BANE
        local.speech.localRecognition = .qwen3_17B
        local.speech.localCleanup = false
        var remote = AppSettings()
        remote.speech.engine = .local
        remote.speech.localModel = .appleSpeech
        remote.speech.localRecognition = .qwen3_06B
        remote.speech.localCleanup = true
        let merged = ICloudSettingsSync.merge(
            local: local,
            localUpdatedAt: Date(timeIntervalSince1970: 1),
            remote: ICloudSettingsPayload(from: remote, updatedAt: Date(timeIntervalSince1970: 100))
        )
        #expect(merged.speech.engine == .onDevice, "Remote .local must not override device .onDevice")
        #expect(
            merged.speech.localModel == .qwen3ASR17BANE,
            "ICloudSettingsSync clobbered device's 1.7B ANE selection with remote Apple Speech"
        )
    }

    // MARK: - Unified decimal file size helper (never hardcoded 2.14 GB or mixed 1.76 GB)

    @Test func evalUnifiedOnDeviceSizeFormattingAndNoHardcoded214GB() throws {
        let settingsText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        #expect(!settingsText.contains("2.14 GB"), "SettingsView must not hardcode binary 2.14 GB; use decimal formatter matching catalog")
        #expect(!settingsText.contains("2.14 GB"), "Use ByteCountFormatter(.file) uniformly across all on-device models")
    }

    // MARK: - Provider-First lifecycle & manual-only mirror invariant

    @Test @MainActor func evalLocalANEProviderHiddenUntilAddedOrInstalled() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-ane-life-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.ane.life.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        #expect(model.isLocalANEProviderActive == false, "Fresh cloud/Apple-only users must not have On-Device ANE forced into Providers")
        model.addLocalANEProvider()
        #expect(model.isLocalANEProviderActive == true, "Explicitly adding On-Device ANE shows it as a peer provider")
        model.removeLocalANEProvider()
        #expect(model.isLocalANEProviderActive == false, "Removing On-Device ANE hides it cleanly and falls back to Apple Speech")
        #expect(model.settings.speech.engine == .onDevice)
        #expect(model.settings.speech.localModel == .appleSpeech)
    }

    @Test func evalSpeechPickerSplitsAppleAndLocalANESymmetrically() throws {
        let pickerText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        #expect(!pickerText.contains("__on_device__"), "ActiveSpeechPickerSheet must not merge Apple Speech and ANE into a single __on_device__ bucket")
        #expect(pickerText.contains("picker.provider.toggle.appleSpeech"), "ActiveSpeechPickerSheet must expose Apple Speech as its own peer provider")
        #expect(pickerText.contains("picker.provider.toggle.localANE"), "ActiveSpeechPickerSheet must expose On-Device ANE as its own peer provider")
    }

    @Test func evalDownloadersNeverAutoFailoverMirrorByDefault() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-mirror-eval-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let h = String(repeating: "a", count: 64)
        let catalogJSON = Data(#"{"version":1,"chunkBytes":1024,"files":{"qasr06am/test.bin":{"bytes":4,"sha256":"\#(h)","chunks":["\#(h)"]}}}"#.utf8)
        let buildDL = try #require(
            ModelDownloader.forBuild(
                catalog: catalogJSON,
                baseURL: "https://huggingface.co/someone/models/resolve/main",
                models: dir.appendingPathComponent("models"),
                root: dir.appendingPathComponent("staging"),
                configuration: .ephemeral
            )
        )
        #expect(buildDL.autoFailoverMirrors == false, "ModelDownloader.forBuild must never silently auto-failover to a mirror")

        let aneSrc = try String(
            contentsOf: Self.uiSourcesURL()
                .deletingLastPathComponent()
                .appendingPathComponent("VoxtKit/Speech/Qwen3ASRANE/Qwen3ASRANEModelStore.swift"),
            encoding: .utf8
        )
        #expect(aneSrc.contains("autoFailoverMirrors: false"), "Qwen3ASRANEModelStore.downloader must never silently auto-failover to a mirror")
    }

    // MARK: - Build 139 behavioral evals: per-model isolation, installed-only pickers, actionable keyboard toggle

    @Test @MainActor func evalPerModelDownloadIsolatesRequestedModelAndUIProgress() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-per-model-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        var files = sampleModels
        files["coreai-08b/model.bin"] = Data("08bweight".utf8)
        let fixture = try makeModelsFixture(dir, files: files)
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.catalog.files.flatMap(\.chunks)) }

        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { downloader.invalidate() }
        let suite = "voxt.permodel.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: nil,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .onDevice
        model.attach(downloader, models: dir.appendingPathComponent("Models"))

        model.downloadLocalSpeechModel(.qwen3_06B)
        #expect(model.isDownloadingLocalParts([ModelCatalog.firstPart]) == true)
        #expect(model.isDownloadingLocalParts(LocalCleanupChoice.qwen35_08B.parts) == false)
        #expect(model.isDownloadingLocalParts(LocalCleanupChoice.qwen3_4B.parts) == false)
        #expect(Set(downloader.catalog.files.map(\.part)) == [ModelCatalog.firstPart])
        #expect(model.settings.speech.engine == .onDevice, "Downloading 0.6B must never hijack the active engine")

        model.downloadLocalCleanupModel(.qwen35_08B)
        #expect(model.isDownloadingLocalParts(LocalCleanupChoice.qwen35_08B.parts) == true)
        #expect(model.isDownloadingLocalParts([ModelCatalog.firstPart]) == false)
        #expect(model.isDownloadingLocalParts(LocalCleanupChoice.qwen3_4B.parts) == false)
        #expect(Set(downloader.catalog.files.map(\.part)) == Set(LocalCleanupChoice.qwen35_08B.parts))

        let settingsText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        #expect(settingsText.contains("model.isDownloadingLocalParts(parts)"), "localPackageRow must scope progress strictly per model")
        #expect(!settingsText.contains("if let dl = model.download, dl.phase == .downloading || dl.phase == .verifying"))
    }

    @Test @MainActor func evalLanguagePickerOnlyShowsInstalledLocalCleanupModels() throws {
        let pickerText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        #expect(pickerText.contains("model.installedLocalANECleanupModels.filter"), "ActiveLanguagePickerSheet must only list installed local cleanup models")
        #expect(!pickerText.contains("let choices = LocalCleanupChoice.allCases.filter"), "ActiveLanguagePickerSheet must never expose un-downloaded LocalCleanupChoice.allCases")

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-uninstalled-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.uninstalled.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .localANE
        #expect(model.installedLocalANESpeechModels.isEmpty, "Settings flag alone must never report 1.7B as installed without files on disk")
        model.settings.speech.engine = .local
        model.settings.speech.localRecognition = .qwen3_06B
        #expect(model.installedLocalANESpeechModels.isEmpty, "Settings flag alone must never report 0.6B as installed without files on disk")
        #expect(model.installedLocalANECleanupModels.isEmpty)
    }

    @Test @MainActor func evalInKeyboardMicToggleShowsActionableModalInsteadOfSilentDisabled() throws {
        let keyboardText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("KeyboardViews.swift"), encoding: .utf8)
        #expect(!keyboardText.contains(".disabled(!model.canSupportInKeyboardMic)"), "Unavailable in-keyboard mic row must stay tappable to explain why")
        #expect(keyboardText.contains("model.inKeyboardMicUnavailableMessage"))
        #expect(keyboardText.contains("ActiveSpeechPickerSheet(model: model)"))
        #expect(keyboardText.contains(".alert(L(\"Cannot record right in the keyboard\")"))

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-modal-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.kb.modal.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        model.settings.speech.engine = .localANE
        let aneMsg = model.inKeyboardMicUnavailableMessage
        #expect(aneMsg.contains("60 MB"))

        model.settings.speech.engine = .onDevice
        let appleMsg = model.inKeyboardMicUnavailableMessage
        #expect(appleMsg != aneMsg)

        model.settings.speech.engine = .remote
        model.settings.speech.preset = "custom"
        model.settings.speech.endpoint = "https://example.com/custom-asr"
        let remoteMsg = model.inKeyboardMicUnavailableMessage
        #expect(remoteMsg != aneMsg && remoteMsg != appleMsg)
    }

    @Test @MainActor func evalLocalModelsExposeCompileRAMStatusAndLoadUnloadControls() throws {
        let settingsText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        for token in [
            "Compile & load",
            "Load",
            "Unload",
            "Compiled, in RAM, %@",
            "Compiled, not in RAM, %@",
            "Not compiled, not in RAM, %@",
        ] {
            #expect(settingsText.contains(token), "LocalANEModelsView missing required runtime token: \(token)")
        }

        let historyText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        #expect(historyText.contains("model.retryStatusMessage"), "HistoryView must display live stage-aware retry status")
        #expect(!historyText.contains("Processing with current models…"), "HistoryView must not hardcode generic Processing with current models…")

        let savedReadiness = LocalEngines.readiness
        defer { LocalEngines.update { $0 = savedReadiness } }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-retry-msg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.retry.msg.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        model.settings.speech.engine = .local
        model.settings.speech.localRecognition = .qwen3_06B
        let transcribingMsg = model.retryStatusMessage(retryingState: .recognizing, asrReadiness: .ready)
        #expect(!transcribingMsg.isEmpty)

        let loadingMsg = model.retryStatusMessage(retryingState: .recognizing, asrReadiness: .loading)
        #expect(loadingMsg != transcribingMsg)

        let cleanupMsg = model.retryStatusMessage(retryingState: .composing, asrReadiness: .ready)
        #expect(cleanupMsg != loadingMsg && cleanupMsg != transcribingMsg)
    }

    @Test @MainActor func evalLocalModelBusyActionsExplainInsteadOfSilentNoOp() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-busy-feedback-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        var files = sampleModels
        files["coreai-08b/model.bin"] = Data("08bweight".utf8)
        let fixture = try makeModelsFixture(dir, files: files)
        fixture.site.lock.withLock { fixture.site.held = Set(fixture.catalog.files.flatMap(\.chunks)) }

        let downloader = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { downloader.invalidate() }
        let suite = "voxt.busy.feedback.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: nil,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.speech.localRecognition = .qwen3_06B
        model.attach(downloader, models: dir.appendingPathComponent("Models"))

        let asrLoadingReadiness = LocalReadiness(asr: .loading, cleanup: .released(.idle), cleanupWanted: false)
        let idleReadiness = LocalReadiness(asr: .released(.idle), cleanup: .released(.idle), cleanupWanted: false)

        let block08b = model.localPrepareBlockedReason(
            for: LocalCleanupChoice.qwen35_08B.name,
            readiness: asrLoadingReadiness,
            anePhase: .downloaded,
            isDictating: false
        )
        #expect(block08b?.contains(LocalRecognitionChoice.qwen3_06B.name) == true)

        let block17b = model.localPrepareBlockedReason(
            for: LocalRecognitionChoice.qwen3_17B.name,
            readiness: asrLoadingReadiness,
            anePhase: .downloaded,
            isDictating: false
        )
        #expect(block17b?.contains(LocalRecognitionChoice.qwen3_06B.name) == true)

        let block06bBy17b = model.localPrepareBlockedReason(
            for: LocalRecognitionChoice.qwen3_06B.name,
            readiness: idleReadiness,
            anePhase: .compiling(elapsedSeconds: 5),
            isDictating: false
        )
        #expect(block06bBy17b?.contains(LocalRecognitionChoice.qwen3_17B.name) == true)

        let blockDictating = model.localPrepareBlockedReason(
            for: LocalRecognitionChoice.qwen3_06B.name,
            readiness: idleReadiness,
            anePhase: .downloaded,
            isDictating: true
        )
        #expect(blockDictating != nil)

        let blockIdle = model.localPrepareBlockedReason(
            for: LocalRecognitionChoice.qwen3_06B.name,
            readiness: idleReadiness,
            anePhase: .downloaded,
            isDictating: false
        )
        #expect(blockIdle == nil)

        model.downloadLocalSpeechModel(.qwen3_06B)
        #expect(model.activeLocalDownloadModelName == LocalRecognitionChoice.qwen3_06B.name)
        let dlBlock08b = model.localDownloadBlockedReason(
            for: LocalCleanupChoice.qwen35_08B.name,
            parts: LocalCleanupChoice.qwen35_08B.parts
        )
        #expect(dlBlock08b?.contains(LocalRecognitionChoice.qwen3_06B.name) == true)
        let dlBlock06b = model.localDownloadBlockedReason(
            for: LocalRecognitionChoice.qwen3_06B.name,
            parts: [ModelCatalog.firstPart]
        )
        #expect(dlBlock06b == nil)
    }

    @Test @MainActor func evalLocalReadinessTracksModelIdentityWithoutSettingsPollution() throws {
        let savedReadiness = LocalEngines.readiness
        defer { LocalEngines.update { $0 = savedReadiness } }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-readiness-id-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let modelsDir = dir.appendingPathComponent("Models")
        try FileManager.default.createDirectory(at: modelsDir.appendingPathComponent("coreai-08b"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: modelsDir.appendingPathComponent("coreml-4b-am"), withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: modelsDir.appendingPathComponent("coreai-08b/model.bin"))
        try Data("stub".utf8).write(to: modelsDir.appendingPathComponent("coreml-4b-am/model.bin"))
        try Data("stub".utf8).write(to: modelsDir.appendingPathComponent("q4b.gguf"))

        let suite = "voxt.readiness.id.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            channel: nil,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        let fixture = try makeModelsFixture(dir, files: sampleModels)
        let dl = makeDownloader(fixture, root: dir.appendingPathComponent("staging"))
        defer { dl.invalidate() }
        model.attach(dl, models: modelsDir)

        // User's selected cleanup model is 4B, while RAM actually holds 0.8B.
        model.settings.speech.localCleanupModel = .qwen3_4B
        let readiness = LocalReadiness(
            asr: .ready,
            cleanup: .ready,
            cleanupWanted: true,
            loadedASR: .qwen3_06B,
            loadedCleanup: .qwen35_08B
        )
        LocalEngines.update { $0 = readiness }
        model.syncLocalReadiness(readiness)

        #expect(model.localCleanupRuntimeState(.qwen35_08B) == .inRAM)
        if case .inRAM = model.localCleanupRuntimeState(.qwen3_4B) {
            Issue.record("Unloaded 4B must NEVER appear in RAM just because settings.speech.localCleanupModel == .qwen3_4B")
        }

        // Loading another model must not overwrite the user's selected default cleanup model.
        let beforeCleanupChoice = model.settings.speech.localCleanupModel
        model.loadLocalCleanupModelIntoRAM(.qwen35_08B)
        #expect(model.settings.speech.localCleanupModel == beforeCleanupChoice)

        // Deep link routing for keyboard -> foreground local model compile screen.
        #expect(DictationChannel.isLocalModelsSettings(DictationChannel.localModelsCompileURL))
        #expect(RootView.targetTab(for: DictationChannel.localModelsCompileURL) == 2)

        // DictationState round-trips compileNeededModel and tolerates legacy JSON missing the field.
        let encoded = try JSONEncoder().encode(DictationState(phase: .ready, compileNeededModel: "Qwen3-ASR 1.7B"))
        let decoded = try JSONDecoder().decode(DictationState.self, from: encoded)
        #expect(decoded.compileNeededModel == "Qwen3-ASR 1.7B")

        let legacyJSON = #"{"phase":"ready","feature":"transcribe","level":0,"result":"","resultID":0,"message":"","command":0,"aliveUntil":0}"#
        let legacyDecoded = try JSONDecoder().decode(DictationState.self, from: Data(legacyJSON.utf8))
        #expect(legacyDecoded.compileNeededModel == nil)

        // Picker subtitles clearly differentiate RAM, compiled, and uncompiled states.
        let inRAMSub = model.localRuntimeSubtitle(for: .inRAM)
        let compiledSub = model.localRuntimeSubtitle(for: .onDisk(compiled: true))
        let uncompiledSub = model.localRuntimeSubtitle(for: .onDisk(compiled: false))
        #expect(inRAMSub != compiledSub)
        #expect(compiledSub != uncompiledSub)
        #expect(inRAMSub != uncompiledSub)
    }
}
