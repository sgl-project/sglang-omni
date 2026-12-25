import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

private final class FakeCloudKVBacking: CloudKeyValueBacking, @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String: Data] = [:]

    func data(forKey key: String) -> Data? {
        lock.lock()
        defer { lock.unlock() }
        return storage[key]
    }

    func set(_ data: Data?, forKey key: String) {
        lock.lock()
        defer { lock.unlock() }
        if let data {
            storage[key] = data
        } else {
            storage.removeValue(forKey: key)
        }
    }

    @discardableResult
    func synchronize() -> Bool { true }
}

private final class RecordingSyncKeyStore: SyncCapableKeyStore, @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String: String]
    var migrations: [(accounts: Set<String>, synchronizable: Bool)] = []

    init(_ initial: [String: String] = [:]) {
        self.values = initial
    }

    func key(_ account: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return values[account]
    }

    func setKey(_ key: String?, for account: String) throws {
        lock.lock()
        defer { lock.unlock() }
        if let key, !key.isEmpty {
            values[account] = key
        } else {
            values.removeValue(forKey: account)
        }
    }

    func migrateKeys(accounts: [String], toSynchronizable synchronizable: Bool) {
        lock.lock()
        defer { lock.unlock() }
        migrations.append((Set(accounts), synchronizable))
    }
}

@MainActor
@Suite struct ICloudSyncTests {
    private func freshDefaults() -> UserDefaults {
        let suite = "voxt.icloud.test.\(UUID().uuidString)"
        let d = UserDefaults(suiteName: suite)!
        d.removePersistentDomain(forName: suite)
        return d
    }

    @Test func mergeUnionsDictionaryAndSnippetsWhileRespectingTimestampsAndDeviceState() {
        var local = AppSettings()
        local.languageModel = .init(preset: "openai", model: "gpt-4.1-mini")
        local.keyboard.ready = true
        local.diagnostics.enabled = true
        local.lastFeature = .rewrite
        local.dictionary.terms = [Term(term: "Voxt"), Term(term: "LocalTerm")]
        local.snippets = [Snippet(trigger: "addr", text: "Tokyo")]

        var remoteSettings = AppSettings()
        remoteSettings.languageModel = .init(preset: "deepseek", model: "deepseek-chat")
        remoteSettings.translate.targetLanguage = "ja"
        remoteSettings.keyboard.ready = false
        remoteSettings.diagnostics.enabled = false
        remoteSettings.lastFeature = .transcribe
        remoteSettings.dictionary.terms = [Term(term: "voxt"), Term(term: "CloudTerm")]
        remoteSettings.snippets = [Snippet(trigger: "sig", text: "Best, Jingtao")]

        let tOld = Date(timeIntervalSince1970: 1_797_000_000)
        let tNew = Date(timeIntervalSince1970: 1_797_001_000)
        let payload = ICloudSettingsPayload(from: remoteSettings, updatedAt: tNew)

        let merged = ICloudSettingsSync.merge(local: local, localUpdatedAt: tOld, remote: payload)

        // Remote newer scalar prefs win.
        #expect(merged.languageModel.preset == "deepseek")
        #expect(merged.translate.targetLanguage == "ja")
        // Device-local state is NEVER clobbered by remote iCloud payload.
        #expect(merged.keyboard.ready == true)
        #expect(merged.diagnostics.enabled == true)
        #expect(merged.lastFeature == .rewrite)
        // Dictionary and snippets union-merge cleanly without case duplicates.
        let termNames = Set(merged.dictionary.terms.map { $0.term.lowercased() })
        #expect(termNames == Set(["voxt", "localterm", "cloudterm"]))
        #expect(merged.dictionary.terms.count == 3)
        let snippetTriggers = Set(merged.snippets.map(\.trigger))
        #expect(snippetTriggers == Set(["addr", "sig"]))
    }

    @Test func appModelRestoresFromICloudPushesUpdatesAndMigratesKeychainOnToggle() throws {
        let backing = FakeCloudKVBacking()
        let cloudSync = ICloudSettingsSync(backing: backing)

        var seed = AppSettings()
        seed.languageModel = .init(preset: "openai", model: "gpt-4.1-mini")
        seed.translate.targetLanguage = "ja"
        seed.dictionary.terms = [Term(term: "SGLang")]
        cloudSync.push(seed, updatedAt: Date(timeIntervalSince1970: 1_797_100_000))

        // Verify raw serialized iCloud payload never contains secret-looking keys.
        let rawPayload = try #require(backing.data(forKey: ICloudSettingsSync.payloadKey))
        let rawJSON = String(decoding: rawPayload, as: UTF8.self)
        #expect(!rawJSON.contains("sk-"))

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let keys = RecordingSyncKeyStore([KeyAccount.languageModel("openai"): "sk-synced-123"])
        let defaults = freshDefaults()

        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            cloudSync: cloudSync,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        #expect(model.iCloudSyncEnabled == true)
        #expect(model.restoredFromICloud == true)
        #expect(model.settings.translate.targetLanguage == "ja")
        #expect(model.settings.dictionary.terms.contains { $0.term == "SGLang" })

        // Local edits push back to iCloud when enabled.
        model.settings.translate.targetLanguage = "fr"
        model.saveNow()
        #expect(cloudSync.readRemote()?.translate.targetLanguage == "fr")

        // Turning off iCloud sync migrates Keychain to device-only and stops pushing to iCloud KVS.
        model.setICloudSyncEnabled(false)
        #expect(model.iCloudSyncEnabled == false)
        #expect(keys.migrations.last?.synchronizable == false)
        #expect(keys.migrations.last?.accounts.contains(KeyAccount.languageModel("openai")) == true)

        model.settings.translate.targetLanguage = "de"
        model.saveNow()
        #expect(cloudSync.readRemote()?.translate.targetLanguage == "fr")

        // Turning back on migrates Keychain back to synchronizable and pushes latest settings.
        model.setICloudSyncEnabled(true)
        #expect(keys.migrations.last?.synchronizable == true)
        #expect(cloudSync.readRemote()?.translate.targetLanguage == "de")
    }

    @Test func mergeWithTombstonesPreventsDeletedTermsAndSnippetsFromResurrecting() {
        let t1 = Date(timeIntervalSince1970: 1_797_000_000)
        let t2 = Date(timeIntervalSince1970: 1_797_001_000)
        let t3 = Date(timeIntervalSince1970: 1_797_002_000)

        var local = AppSettings()
        local.dictionary.terms = [Term(term: "KeepMe"), Term(term: "DeletedOnRemote")]
        local.snippets = [Snippet(trigger: "keep", text: "ok"), Snippet(trigger: "gone", text: "bye")]

        var remoteSettings = AppSettings()
        remoteSettings.dictionary.terms = [Term(term: "KeepMe"), Term(term: "DeletedLocally")]
        remoteSettings.snippets = [Snippet(trigger: "keep", text: "ok"), Snippet(trigger: "localgone", text: "bye")]

        // Remote deleted "deletedonremote" and "gone" at t2 (> local's t1).
        let remote = ICloudSettingsPayload(
            from: remoteSettings,
            updatedAt: t2,
            deletedTerms: ["deletedonremote": t2],
            deletedSnippets: ["gone": t2]
        )

        // Local deleted "deletedlocally" and "localgone" at t3 (> remote's t2).
        let merged = ICloudSettingsSync.mergeWithTombstones(
            local: local,
            localUpdatedAt: t1,
            localDeletedTerms: ["deletedlocally": t3],
            localDeletedSnippets: ["localgone": t3],
            remote: remote,
            now: t3
        )

        #expect(merged.settings.dictionary.terms.map(\.term) == ["KeepMe"])
        #expect(merged.settings.snippets.map(\.trigger) == ["keep"])
        #expect(merged.deletedTerms["deletedonremote"] == t2)
        #expect(merged.deletedTerms["deletedlocally"] == t3)
        #expect(merged.deletedSnippets["gone"] == t2)
        #expect(merged.deletedSnippets["localgone"] == t3)

        // Re-adding a previously deleted term clears its tombstone.
        let cleared = ICloudSettingsSync.updatedTombstones(
            existing: merged.deletedTerms,
            previousKeys: ["keepme"],
            currentKeys: ["keepme", "deletedlocally"],
            now: t3.addingTimeInterval(60)
        )
        #expect(cleared["deletedlocally"] == nil)
        #expect(cleared["deletedonremote"] == t2)
    }

    @Test func appModelPropagatesTermDeletionTombstoneToICloud() {
        let backing = FakeCloudKVBacking()
        let cloudSync = ICloudSettingsSync(backing: backing)
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = AppModel(
            core: FakeCore(),
            keys: RecordingSyncKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            cloudSync: cloudSync,
            defaults: freshDefaults(),
            microphoneAllowed: { true }
        )

        model.settings.dictionary.terms = [Term(term: "Voxt"), Term(term: "RemoveMe")]
        model.saveNow()
        #expect(cloudSync.readRemote()?.deletedTerms == nil)

        model.settings.dictionary.terms = [Term(term: "Voxt")]
        model.saveNow()
        #expect(cloudSync.readRemote()?.deletedTerms?["removeme"] != nil)
    }

    @Test func olderPeerWithoutProviderAccountsReconcilesLocalProviderAccounts() {
        var local = AppSettings()
        local.providerAccounts = [
            ProviderAccount(
                id: "openai",
                providerID: "openai",
                llmBaseURL: "https://stale.example/v1",
                supportsSpeech: true,
                supportsLanguage: true
            )
        ]

        var remoteSettings = AppSettings()
        remoteSettings.savedLanguageModels = [
            SavedProviderProfile(id: "openai", endpoint: "https://synced.example/v1", model: "gpt-4.1")
        ]
        remoteSettings.providerAccounts = []

        let tOld = Date(timeIntervalSince1970: 1_797_000_000)
        let tNew = Date(timeIntervalSince1970: 1_797_001_000)
        var payload = ICloudSettingsPayload(from: remoteSettings, updatedAt: tNew)
        payload.providerAccounts = nil

        let merged = ICloudSettingsSync.merge(local: local, localUpdatedAt: tOld, remote: payload)
        #expect(merged.providerAccounts.first(where: { $0.id == "openai" })?.llmBaseURL == "https://synced.example/v1")
    }

    /// A backup's choice this iPhone cannot run goes back to a model it can.
    @Test func modelsThisIPhoneCannotRunFallBack() {
        var chosen = AppSettings().speech
        (chosen.localRecognition, chosen.localCleanupModel) = (.qwen3_17B, .qwen35_08B)
        for (device, recognition, cleanup) in [(Qwen3ASRANEDeviceCapability.supported, LocalRecognitionChoice.qwen3_17B, LocalCleanupChoice.qwen35_08B),
                                               (.borderlineMemory(ramGB: 5.6), .qwen3_17B, .qwen35_08B),
                                               (.unsupportedMemory(ramGB: 3.7), .qwen3_06B, .qwen35_08B),
                                               (.unsupportedOS, .qwen3_06B, .qwen3_4B)] {
            var speech = chosen
            speech.dropUnsupportedLocalModels(on: device)
            #expect(speech.localRecognition == recognition)
            #expect(speech.localCleanupModel == cleanup)
        }
    }

    /// Another device's local models may not be here: it can neither turn them on nor off on this one, nor change
    /// which ones run or how they share the memory. Its other speech settings still come over.
    @Test func mergeKeepsTheLocalModelsOfThisDevice() {
        var other = AppSettings()
        other.speech.engine = .local
        (other.speech.localRecognition, other.speech.localCleanup) = (.qwen3_17B, false)
        (other.speech.localCleanupModel, other.speech.localMemory) = (.qwen35_08B, .together)
        other.speech.requireOffline = false
        var own = AppSettings()
        for engine in [SpeechEngineKind.remote, .onDevice, .local] {
            own.speech.engine = engine
            own.speech.localMemory = .turns
            var expected = own.speech
            expected.requireOffline = false
            for remoteEngine in [SpeechEngineKind.local, .remote] where remoteEngine == .local || engine == .local {
                other.speech.engine = remoteEngine
                let merged = ICloudSettingsSync.merge(local: own, localUpdatedAt: Date(timeIntervalSince1970: 1),
                                                      remote: ICloudSettingsPayload(from: other, updatedAt: Date(timeIntervalSince1970: 2)))
                #expect(merged.speech == expected, "\(engine) here, \(remoteEngine) there")
            }
        }
        own.speech.engine = .onDevice
        other.speech.engine = .remote
        #expect(ICloudSettingsSync.merge(local: own, localUpdatedAt: .distantPast, remote: .init(from: other)).speech.engine == .remote)
    }
}
