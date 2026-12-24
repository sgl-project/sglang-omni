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

        model.useLocalModels()
        #expect(model.settings.speech.engine == originalEngine, "MDM .speechModel lock must block useLocalModels")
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
}
