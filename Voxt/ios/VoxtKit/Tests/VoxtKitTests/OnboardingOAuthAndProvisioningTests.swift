import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite("Onboarding OAuth & Zero-Server Provisioning")
struct OnboardingOAuthAndProvisioningTests {
    @MainActor
    @Test func openRouterAuthResultActivatesWhenNoLLMIsReady() {
        let (model, dir, defaults, suite) = makeIsolatedModel()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        #expect(model.llmReady == false)
        _ = model.applyOpenRouterAuthResult(ProviderAuthResult(provider: "openrouter", credentialKind: "api_key", secret: "sk-or-test-123"))

        #expect(model.llmReady == true)
        #expect(model.settings.languageModel.preset == "openrouter")
        #expect(model.keys.key(KeyAccount.languageModel("openrouter")) == "sk-or-test-123")
    }

    @MainActor
    @Test func openRouterAuthResultPreservesExistingActiveLLM() {
        let (model, dir, defaults, suite) = makeIsolatedModel()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        model.settings.languageModel.preset = "openai"
        _ = model.saveKey("sk-openai-existing", for: KeyAccount.languageModel("openai"))
        model.saveNow()
        #expect(model.llmReady == true)

        _ = model.applyOpenRouterAuthResult(ProviderAuthResult(provider: "openrouter", credentialKind: "api_key", secret: "sk-or-secondary"))

        #expect(model.settings.languageModel.preset == "openai")
        #expect(model.keys.key(KeyAccount.languageModel("openrouter")) == "sk-or-secondary")
    }

    @MainActor
    @Test func mdmManagedConfigurationAppliesGatewayLocksTermsAndMCPIdempotently() {
        let dir = scratchDirectory()
        let suite = "voxt.mdm.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        let managed: [String: Any] = [
            "organization": "Acme Corp",
            "llmProviderName": "Acme Gateway",
            "llmBaseURL": "https://ai.acme.example/v1",
            "llmModel": "gpt-4.1-mini",
            "enforceLocalSpeech": true,
            "disableICloudSync": true,
            "dictionaryTerms": ["VoxtCore", "SGLang"],
            "mcpServers": [
                ["name": "Acme Linear", "url": "https://mcp.acme.example/linear"]
            ],
        ]
        defaults.set(managed, forKey: VoxtProvisioningProfile.managedDefaultsKey)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        #expect(model.activeManagedOrganization == "Acme Corp")
        let gateway = model.configuredProviderAccounts.first {
            $0.llmBaseURL == "https://ai.acme.example/v1"
        }
        #expect(gateway != nil)
        #expect(model.settings.languageModel.model == "gpt-4.1-mini")
        #expect(model.settings.speech.engine != .remote)
        #expect(model.iCloudSyncEnabled == false)
        #expect(defaults.bool(forKey: ICloudSettingsSync.enabledDefaultsKey) == false)

        let termNames = model.settings.dictionary.terms.map(\.term)
        #expect(termNames.contains("VoxtCore"))
        #expect(termNames.contains("SGLang"))
        #expect(model.settings.connectors.contains { $0.endpoint == "https://mcp.acme.example/linear" })

        // Re-applying must remain strictly idempotent (zero duplicate accounts, terms, or connectors).
        model.applyManagedConfigurationIfPresent()
        let matchingGateways = model.configuredProviderAccounts.filter {
            $0.llmBaseURL == "https://ai.acme.example/v1"
        }
        #expect(matchingGateways.count == 1)
        #expect(model.settings.dictionary.terms.filter { $0.term == "VoxtCore" }.count == 1)
        #expect(model.settings.connectors.filter { $0.endpoint == "https://mcp.acme.example/linear" }.count == 1)
    }

    @MainActor
    @Test func setupURLRoundTripsRejectsInsecureAndRequiresConfirmation() async {
        let (model, dir, defaults, suite) = makeIsolatedModel()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        let profile = VoxtProvisioningProfile(
            organization: "Studio",
            llmProviderName: "Studio Gateway",
            llmBaseURL: "https://llm.studio.example/v1",
            llmModel: "gpt-4.1",
            enforceLocalSpeech: true,
            disableICloudSync: true,
            dictionaryTerms: ["KotoKit"],
            mcpServers: [ProvisionedMCPServer(name: "Studio Docs", url: "https://mcp.studio.example/docs")]
        )
        guard let url = profile.encodeSetupURL() else {
            Issue.record("Failed to encode setup URL")
            return
        }
        #expect(VoxtProvisioningProfile.isSetupURL(url))
        #expect(VoxtProvisioningProfile.parseSetupURL(url) == profile)

        // Insecure non-loopback HTTP must be rejected.
        let insecure = VoxtProvisioningProfile(llmBaseURL: "http://evil.example/v1")
        #expect(insecure.validated() == nil)
        #expect(insecure.encodeSetupURL() == nil)

        // Loopback HTTP is allowed for local gateways (Ollama / vLLM / LM Studio).
        let loopback = VoxtProvisioningProfile(llmBaseURL: "http://127.0.0.1:11434/v1")
        #expect(loopback.validated() != nil)

        // Opening a setup URL must stage without mutating settings until confirmed.
        let originalTermsCount = model.settings.dictionary.terms.count
        await model.handleExternalURL(url)
        #expect(model.pendingProvisioningProfile == profile)
        #expect(model.settings.dictionary.terms.count == originalTermsCount)

        // Cancelling clears staged profile without applying.
        model.cancelPendingProvisioningProfile()
        #expect(model.pendingProvisioningProfile == nil)
        #expect(model.settings.dictionary.terms.count == originalTermsCount)

        // Re-opening and confirming applies cleanly.
        await model.handleExternalURL(url)
        model.confirmPendingProvisioningProfile()
        #expect(model.pendingProvisioningProfile == nil)
        #expect(model.settings.dictionary.terms.contains { $0.term == "KotoKit" })
        #expect(model.settings.connectors.contains { $0.endpoint == "https://mcp.studio.example/docs" })
    }

    @Test func onboardingOAuthAndProvisioningStringsExistInEnglishAndSimplifiedChinese() throws {
        let requiredKeys = [
            "Claude, GPT, Gemini, and more",
            "Sign in with ChatGPT",
            "Use your OpenAI account",
            "Use an API key",
            "OpenAI, Anthropic, custom gateway",
            "Apply configuration?",
            "Apply",
        ]
        for locale in ["en", "zh-Hans"] {
            let path = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("Sources/VoxtUI/Resources/\(locale).lproj/Localizable.strings")
            let dict = NSDictionary(contentsOf: path) as? [String: String] ?? [:]
            for key in requiredKeys {
                #expect(dict[key]?.isEmpty == false, "Missing l10n key '\(key)' in \(locale).lproj/Localizable.strings")
            }
        }
    }

    @MainActor
    private func makeIsolatedModel() -> (AppModel, URL, UserDefaults, String) {
        let dir = scratchDirectory()
        let suite = "voxt.onboarding.oauth.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        return (model, dir, defaults, suite)
    }
}
