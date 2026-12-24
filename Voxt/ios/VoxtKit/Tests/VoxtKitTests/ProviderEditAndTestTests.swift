import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

private final class ProviderTestKeyStore: SyncCapableKeyStore, @unchecked Sendable {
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
@Suite struct ProviderEditAndTestTests {
    private func freshDefaults() -> UserDefaults {
        let suite = "voxt.provider.edit.test.\(UUID().uuidString)"
        let d = UserDefaults(suiteName: suite)!
        d.removePersistentDomain(forName: suite)
        return d
    }

    private func makeModel(keys: ProviderTestKeyStore = ProviderTestKeyStore()) -> AppModel {
        AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: scratchDirectory(),
            saveDelay: .zero,
            defaults: freshDefaults(),
            microphoneAllowed: { true }
        )
    }

    @Test func customProviderAddModelUpdatesSlotWithoutSwitchingActiveGlobalProvider() {
        let keys = ProviderTestKeyStore([KeyAccount.languageModel("openai"): "sk-openai"])
        let model = makeModel(keys: keys)
        model.settings.languageModel = .init(preset: "openai", model: "gpt-4.1-mini")
        model.settings.activeLanguageModelID = "openai"

        let (custom, err) = model.createCustomOpenAICompatibleAccount(
            label: "KIMI",
            llmBaseURL: "https://inference.example/v1",
            apiKey: "sk-kimi-1"
        )
        #expect(err == nil)
        model.addCustomModelID("kimi-k2.5", to: custom.id)

        // Active global provider stays openai.
        #expect(model.settings.languageModel.preset == "openai")
        #expect(model.settings.languageModel.model == "gpt-4.1-mini")

        // Custom provider's own saved profile & test model resolver point to kimi-k2.5.
        let saved = model.settings.savedLanguageModels.first(where: { $0.id == custom.id })
        #expect(saved?.model == "kimi-k2.5")
        let fresh = model.configuredProviderAccounts.first(where: { $0.id == custom.id })!
        #expect(model.resolvedTestLanguageModelID(for: fresh) == "kimi-k2.5")
    }

    @Test func editingCustomProviderModelAndKeyUpdatesTestModelImmediately() {
        let keys = ProviderTestKeyStore()
        let model = makeModel(keys: keys)

        let (custom, _) = model.createCustomOpenAICompatibleAccount(
            label: "KIMI",
            llmBaseURL: "https://old.example/v1",
            apiKey: "sk-old"
        )
        model.addCustomModelID("old-model", to: custom.id)

        // Edit endpoint + key in place, disable old-model, add new-model.
        var edited = model.configuredProviderAccounts.first(where: { $0.id == custom.id })!
        edited.llmBaseURL = "https://new.example/v1"
        _ = model.saveProviderAccount(edited, apiKey: "sk-new")
        model.setModelEnabled(false, modelID: "old-model", accountID: custom.id)
        model.addCustomModelID("new-model", to: custom.id)

        let saved = model.settings.savedLanguageModels.first(where: { $0.id == custom.id })
        #expect(saved?.endpoint == "https://new.example/v1")
        #expect(saved?.model == "new-model")
        #expect(keys.key(KeyAccount.languageModel(custom.id)) == "sk-new")

        let fresh = model.configuredProviderAccounts.first(where: { $0.id == custom.id })!
        #expect(model.resolvedTestLanguageModelID(for: fresh) == "new-model")
        #expect(model.resolvedTestLanguageModelID(for: fresh, preferredModel: "kimi-override") == "kimi-override")
    }

    @Test func detailHydrationPrefersLiveAccountOverStaleSnapshot() {
        let stale = ProviderAccount(
            id: "custom",
            providerID: "custom",
            label: "Old",
            llmBaseURL: "https://old.example/v1",
            supportsSpeech: false,
            supportsLanguage: true
        )
        let live = ProviderAccount(
            id: "custom",
            providerID: "custom",
            label: "KIMI",
            llmBaseURL: "https://new.example/v1",
            supportsSpeech: false,
            supportsLanguage: true
        )
        let chosen = ProviderAccountDetailView.preferredAccountForHydration(live: live, existing: stale)
        #expect(chosen?.label == "KIMI")
        #expect(chosen?.llmBaseURL == "https://new.example/v1")
    }

    @Test func reconcileAddsImportedModelToCustomAndEnabledLists() {
        var settings = AppSettings()
        settings.providerAccounts = [
            ProviderAccount(
                id: "custom",
                providerID: "custom",
                label: "KIMI",
                llmBaseURL: "https://old.example/v1",
                supportsSpeech: false,
                supportsLanguage: true,
                enabledModels: ["existing-model"],
                customModelIDs: ["existing-model"]
            )
        ]
        settings.savedLanguageModels = [
            SavedProviderProfile(id: "custom", endpoint: "https://fresh.example/v1", model: "imported-kimi")
        ]
        settings.reconcileProviderAccountsFromSavedProfiles()

        let acc = settings.providerAccounts[0]
        #expect(acc.llmBaseURL == "https://fresh.example/v1")
        #expect(acc.customModelIDs.contains("imported-kimi"))
        #expect(acc.enabledModels.contains("imported-kimi"))
    }

    @Test func importProtectsCustomSlotModelWhenEndpointIsProtected() throws {
        let keys = ProviderTestKeyStore([KeyAccount.languageModel("custom"): "sk-local-custom"])
        let model = makeModel(keys: keys)
        model.settings.languageModel = .init(preset: "custom", baseURL: "https://local-gw.example/v1", model: "local-model")
        model.settings.savedLanguageModels = [
            SavedProviderProfile(id: "custom", endpoint: "https://local-gw.example/v1", model: "local-model")
        ]

        var incoming = Library()
        incoming.languageModel = CoreProvider(preset: "custom", baseURL: "https://other-gw.example/v1", model: "other-model")
        incoming.keys = [KeyAccount.languageModel("custom"): "sk-other"]

        _ = try model.applyLibrary(incoming)
        #expect(model.settings.languageModel.baseURL == "https://local-gw.example/v1")
        #expect(model.settings.languageModel.model == "local-model")
        #expect(model.settings.savedLanguageModels.first(where: { $0.id == "custom" })?.model == "local-model")
    }
}
