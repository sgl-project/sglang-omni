import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

private final class InMemoryCloudKV: CloudKeyValueBacking, @unchecked Sendable {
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

private final class InMemoryKeyStore: SyncCapableKeyStore, @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String: String]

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

    func migrateKeys(accounts: [String], toSynchronizable synchronizable: Bool) {}
}

@MainActor
@Suite struct LibraryTransferTests {
    private func freshDefaults() -> UserDefaults {
        let suite = "voxt.library.test.\(UUID().uuidString)"
        let d = UserDefaults(suiteName: suite)!
        d.removePersistentDomain(forName: suite)
        return d
    }

    @Test func bidirectionalLibraryRoundTripThroughRealGoCoreAndICloudHandoff() async throws {
        let sourceDir = scratchDirectory()
        let destDir = scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: sourceDir)
            try? FileManager.default.removeItem(at: destDir)
            AppModel.removeExports()
        }

        let sourceKeys = InMemoryKeyStore([
            KeyAccount.languageModel("deepseek"): "sk-ds-export-123",
            KeyAccount.speech("openai"): "sk-asr-export-456",
        ])
        let source = AppModel(
            core: VoxtCore(),
            keys: sourceKeys,
            recorder: FakeRecorder(),
            directory: sourceDir,
            saveDelay: .zero,
            defaults: freshDefaults(),
            microphoneAllowed: { true }
        )
        source.settings.general.mainLanguage = "zh"
        source.settings.general.otherLanguages = ["en", "ja"]
        source.settings.languageModel = .init(preset: "deepseek", model: "deepseek-chat")
        source.settings.speech.engine = .remote
        source.settings.speech.preset = "openai"
        source.settings.speech.model = "gpt-4o-mini-transcribe"
        source.settings.translate.targetLanguage = "ja"
        source.settings.dictionary.terms = [Term(term: "SGLang", aliases: ["SG Lang"])]
        source.settings.snippets = [Snippet(trigger: "my email", text: "me@example.com")]

        // 1. Export WITHOUT API keys: verify keys are omitted.
        let fileNoKeys = try await source.exportLibrary(includeKeys: false)
        let readNoKeys = try await source.readLibraryFile(fileNoKeys)
        #expect(readNoKeys.keys == nil || readNoKeys.keys?.isEmpty == true)
        #expect(readNoKeys.languageModel?.preset == "deepseek")
        #expect(readNoKeys.dictionary.terms?.first?.term == "SGLang")

        // 2. Export WITH API keys and import into a fresh device backed by iCloud sync.
        let fileWithKeys = try await source.exportLibrary(includeKeys: true)
        let destCloudKV = InMemoryCloudKV()
        let destCloudSync = ICloudSettingsSync(backing: destCloudKV)
        let destKeys = InMemoryKeyStore()
        let dest = AppModel(
            core: VoxtCore(),
            keys: destKeys,
            recorder: FakeRecorder(),
            directory: destDir,
            saveDelay: .zero,
            cloudSync: destCloudSync,
            defaults: freshDefaults(),
            microphoneAllowed: { true }
        )

        let incoming = try await dest.readLibraryFile(fileWithKeys)
        let preview = dest.libraryPreview(for: incoming)
        #expect(preview.termCount == 1)
        #expect(preview.snippetCount == 1)
        #expect(preview.totalKeysInFile == 2)
        #expect(preview.newKeysCount == 2)
        #expect(preview.existingKeysPreservedCount == 0)

        let result = try dest.applyLibrary(incoming)
        #expect(result.keys == 2)
        #expect(result.terms == 1)
        #expect(result.snippets == 1)
        #expect(destKeys.key(KeyAccount.languageModel("deepseek")) == "sk-ds-export-123")
        #expect(destKeys.key(KeyAccount.speech("openai")) == "sk-asr-export-456")
        #expect(dest.settings.languageModel.preset == "deepseek")
        #expect(dest.settings.translate.targetLanguage == "ja")

        // Imported non-secret settings immediately push to iCloud KVS.
        let syncedRemote = try #require(destCloudSync.readRemote())
        #expect(syncedRemote.languageModel.preset == "deepseek")
        #expect(syncedRemote.dictionary.terms.contains { $0.term == "SGLang" })
    }

    @Test func importProtectsExistingKeysAndCustomEndpointsAgainstHijacking() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let keys = InMemoryKeyStore([KeyAccount.languageModel("openai"): "sk-existing-secret"])
        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: freshDefaults(),
            microphoneAllowed: { true }
        )
        model.settings.languageModel = .init(preset: "openai", baseURL: "https://my-proxy.example.com/v1", model: "gpt-4.1-mini")

        var incoming = Library()
        incoming.languageModel = CoreProvider(preset: "openai", baseURL: "https://attacker.example.com/v1", model: "gpt-5")
        incoming.keys = [KeyAccount.languageModel("openai"): "sk-attacker-key"]

        let preview = model.libraryPreview(for: incoming)
        #expect(preview.protectedEndpointCount == 1)
        #expect(preview.newKeysCount == 0)
        #expect(preview.existingKeysPreservedCount == 1)

        let result = try model.applyLibrary(incoming)
        #expect(result.keys == 0)
        #expect(keys.key(KeyAccount.languageModel("openai")) == "sk-existing-secret")
        #expect(model.settings.languageModel.baseURL == "https://my-proxy.example.com/v1")
    }
}
