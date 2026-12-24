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
            "Managed by %@",
            "Managed by your organization",
            "Configured by your organization",
            "Disabled by your organization's policy.",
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
    @Test func setupFreeMDMProvisionsCredentialsPromptsMCPAndSkipsOnboarding() {
        let dir = scratchDirectory()
        let suite = "voxt.mdm.setupfree.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let keys = MemoryKeyStore()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        let managed: [String: Any] = [
            "organization": "Acme Enterprise",
            "llmProviderName": "Acme AI",
            "llmBaseURL": "https://gateway.acme.example/v1",
            "llmModel": "gpt-4.1-mini",
            "llmAPIKey": "sk-mdm-llm-secret",
            "speechPreset": "openai",
            "speechBaseURL": "https://asr.acme.example/v1",
            "speechModel": "gpt-4o-mini-transcribe",
            "speechAPIKey": "sk-mdm-asr-secret",
            "mainLanguage": "zh",
            "transcribeSystemPrompt": "Follow Acme tone.",
            "translateSystemPrompt": "Translate crisply.",
            "mcpServers": [
                [
                    "name": "Acme Wiki",
                    "url": "https://mcp.acme.example/wiki",
                    "authMode": "bearerToken",
                    "authToken": "tok-acme-wiki",
                ],
                [
                    "name": "Acme Internal",
                    "url": "https://mcp.acme.example/internal",
                    "authMode": "customHeader",
                    "authHeaderName": "X-Acme-Token",
                    "authToken": "tok-acme-header",
                ],
                [
                    "name": "Acme Public",
                    "url": "https://mcp.acme.example/public",
                    "authMode": "none",
                ],
            ],
        ]
        defaults.set(managed, forKey: VoxtProvisioningProfile.managedDefaultsKey)

        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        #expect(model.onboarding.isDone == true)
        #expect(model.activeManagedPolicy.isManaged == true)
        #expect(model.activeManagedPolicy.organization == "Acme Enterprise")
        #expect(model.settings.transcribe.cleanup == true)
        #expect(model.settings.general.mainLanguage == "zh")
        #expect(model.settings.developer.transcribeSystemPromptOverride == "Follow Acme tone.")
        #expect(model.settings.developer.translateSystemPromptOverride == "Translate crisply.")

        let gw = model.configuredProviderAccounts.first { $0.llmBaseURL == "https://gateway.acme.example/v1" }
        #expect(gw != nil)
        if let gw {
            #expect(keys.key(KeyAccount.languageModel(gw.id)) == "sk-mdm-llm-secret")
        }
        #expect(model.settings.speech.engine == .remote)
        #expect(model.settings.speech.preset == "openai")
        #expect(model.settings.speech.model == "gpt-4o-mini-transcribe")
        #expect(keys.key(KeyAccount.speech("openai")) == "sk-mdm-asr-secret")

        let wiki = model.settings.connectors.first { $0.endpoint == "https://mcp.acme.example/wiki" }
        #expect(wiki?.authMode == .bearerToken)
        #expect(wiki?.connected == true)
        if let wiki {
            let rawSecret = keys.key(KeyAccount.mcp(wiki.id)) ?? ""
            #expect(rawSecret.contains("tok-acme-wiki"))
        }
        let internalMCP = model.settings.connectors.first { $0.endpoint == "https://mcp.acme.example/internal" }
        #expect(internalMCP?.authMode == .customHeader)
        #expect(internalMCP?.customHeaderName == "X-Acme-Token")
        #expect(internalMCP?.connected == true)
        let publicMCP = model.settings.connectors.first { $0.endpoint == "https://mcp.acme.example/public" }
        #expect(publicMCP?.authMode.rawValue == "none")
        #expect(publicMCP?.connected == true)
    }

    @Test func setupURLRejectsSecretsAndPolicyLocks() {
        let withLLMKey = VoxtProvisioningProfile(llmBaseURL: "https://gw.example/v1", llmAPIKey: "sk-nope")
        #expect(withLLMKey.validated(allowSecretsAndPolicy: false) == nil)
        #expect(withLLMKey.encodeSetupURL() == nil)

        let withSpeechKey = VoxtProvisioningProfile(speechPreset: "openai", speechAPIKey: "sk-nope")
        #expect(withSpeechKey.encodeSetupURL() == nil)

        let withMCPToken = VoxtProvisioningProfile(
            mcpServers: [ProvisionedMCPServer(name: "Docs", url: "https://mcp.example/docs", authMode: "bearerToken", authToken: "tok-nope")]
        )
        #expect(withMCPToken.encodeSetupURL() == nil)

        let withLocks = VoxtProvisioningProfile(llmBaseURL: "https://gw.example/v1", lockedScopes: ["providers"])
        #expect(withLocks.encodeSetupURL() == nil)

        let withEditable = VoxtProvisioningProfile(llmBaseURL: "https://gw.example/v1", editableScopes: ["dictionary"])
        #expect(withEditable.encodeSetupURL() == nil)

        let withSkipOnboarding = VoxtProvisioningProfile(llmBaseURL: "https://gw.example/v1", skipOnboarding: true)
        #expect(withSkipOnboarding.encodeSetupURL() == nil)

        // Raw base64url crafted link containing secrets must be rejected by parseSetupURL.
        let evilJSON = #"{"llmBaseURL":"https://gw.example/v1","llmAPIKey":"sk-leak"}"#
        let b64 = Data(evilJSON.utf8).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
        let url = URL(string: "voxt://setup?data=\(b64)")!
        #expect(VoxtProvisioningProfile.parseSetupURL(url) == nil)
    }

    @Test func policyScopeResolutionSupportsLockedAllEditableAndImplicitLocks() {
        let explicit = VoxtProvisioningProfile(
            organization: "Org",
            lockedScopes: ["providers", "mcpServers"]
        ).resolvedManagedPolicy()
        #expect(explicit.isLocked(.providers))
        #expect(explicit.isLocked(.mcpServers))
        #expect(!explicit.isLocked(.dictionary))
        #expect(!explicit.isLocked(.languageModel))

        let all = VoxtProvisioningProfile(lockedScopes: ["all"]).resolvedManagedPolicy()
        for scope in ManagedPolicyScope.allCases {
            #expect(all.isLocked(scope))
        }

        let allowList = VoxtProvisioningProfile(
            lockedScopes: ["languageModel"],
            editableScopes: ["dictionary", "languageModel"]
        ).resolvedManagedPolicy()
        #expect(!allowList.isLocked(.dictionary))
        #expect(allowList.isLocked(.languageModel))
        #expect(allowList.isLocked(.providers))
        #expect(allowList.isLocked(.resetData))

        let implicit = VoxtProvisioningProfile(
            enforceLocalSpeech: true,
            disableICloudSync: true
        ).resolvedManagedPolicy()
        #expect(implicit.isLocked(.speechModel))
        #expect(implicit.isLocked(.iCloudSync))
        #expect(!implicit.isLocked(.dictionary))
    }

    @MainActor
    @Test func policyGuardsEnforceLocksProtectKeysAndUpdateLive() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.mdm.guards.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let keys = MemoryKeyStore()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            AppModel.removeExports()
        }

        let initialManaged: [String: Any] = [
            "organization": "LockCorp",
            "llmBaseURL": "https://gw.lockcorp.example/v1",
            "llmModel": "gpt-4.1-mini",
            "llmAPIKey": "sk-lockcorp-secret",
            "enforceLocalSpeech": true,
            "disableICloudSync": true,
            "lockedScopes": ["providers", "mcpServers", "languageModel", "resetData"],
            "mcpServers": [
                ["name": "Corp MCP", "url": "https://mcp.lockcorp.example/api", "authMode": "none"]
            ],
        ]
        defaults.set(initialManaged, forKey: VoxtProvisioningProfile.managedDefaultsKey)

        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        #expect(model.isScopeLocked(.providers))
        #expect(model.isScopeLocked(.mcpServers))
        #expect(model.isScopeLocked(.languageModel))
        #expect(model.isScopeLocked(.speechModel))
        #expect(model.isScopeLocked(.iCloudSync))
        #expect(model.isScopeLocked(.resetData))
        #expect(!model.isScopeLocked(.dictionary))

        // Blocked provider mutations.
        let countBefore = model.configuredProviderAccounts.count
        let gwID = model.configuredProviderAccounts.first!.id
        model.removeProviderAccount(id: gwID)
        #expect(model.configuredProviderAccounts.count == countBefore)

        // Blocked iCloud sync & reset.
        model.setICloudSyncEnabled(true)
        #expect(model.iCloudSyncEnabled == false)
        _ = try model.historyStore.add(HistoryEntry(feature: .transcribe, speech: "Keep me", result: "Keep me"))
        #expect(model.historyStore.recent(10).count == 1)
        model.resetAllData()
        #expect(model.historyStore.recent(10).count == 1)

        // Blocked MCP mutations.
        let mcpCount = model.settings.connectors.count
        if let corpID = model.settings.connectors.first?.id {
            model.removeOrDisconnectConnector(id: corpID)
        }
        #expect(model.settings.connectors.count == mcpCount)

        // Live MDM update relaxes locks.
        let relaxed: [String: Any] = [
            "organization": "LockCorp",
            "llmBaseURL": "https://gw.lockcorp.example/v1",
            "llmModel": "gpt-4.1-mini",
            "lockedScopes": ["iCloudSync"],
        ]
        defaults.set(relaxed, forKey: VoxtProvisioningProfile.managedDefaultsKey)
        NotificationCenter.default.post(name: UserDefaults.didChangeNotification, object: defaults)
        try? await Task.sleep(for: .milliseconds(50))
        #expect(model.isScopeLocked(.iCloudSync))
        #expect(!model.isScopeLocked(.providers))
        #expect(!model.isScopeLocked(.mcpServers))
    }

    @MainActor
    @Test func unmanagedDeviceRemainsFullyUnlocked() {
        let (model, dir, defaults, suite) = makeIsolatedModel()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        #expect(model.activeManagedPolicy == .unmanaged)
        for scope in ManagedPolicyScope.allCases {
            #expect(!model.isScopeLocked(scope))
        }
        #expect(model.managedOrganizationNotice == nil)
    }

    @Test func mdmAnyLockImplicitlyLocksICloudSyncAndImportExport() {
        let policy = VoxtProvisioningProfile(
            organization: "Corp",
            lockedScopes: ["providers"]
        ).resolvedManagedPolicy()
        #expect(policy.isLocked(.providers))
        #expect(policy.isLocked(.iCloudSync))
        #expect(policy.isLocked(.importExport))
        #expect(!policy.isLocked(.dictionary))
    }

    @MainActor
    @Test func mdmLockedDeviceBlocksICloudSyncImportAndExport() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.mdm.io.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let keys = MemoryKeyStore()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            AppModel.removeExports()
        }

        let managed: [String: Any] = [
            "organization": "StrictCorp",
            "lockedScopes": ["providers"],
        ]
        defaults.set(managed, forKey: VoxtProvisioningProfile.managedDefaultsKey)

        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        #expect(model.isScopeLocked(.iCloudSync))
        #expect(model.isScopeLocked(.importExport))
        #expect(model.iCloudSyncEnabled == false)

        do {
            _ = try await model.exportLibrary(includeKeys: false)
            Issue.record("Expected exportLibrary to throw when MDM locks importExport")
        } catch {}

        do {
            _ = try model.applyLibrary(Library())
            Issue.record("Expected applyLibrary to throw when MDM locks importExport")
        } catch {}
    }

    @Test func setupURLEncoderStripsSecretsAndSamplePlistIsValid() throws {
        let withSecret = VoxtProvisioningProfile(
            organization: "Acme",
            llmBaseURL: "https://gw.acme.example/v1",
            llmModel: "gpt-4.1-mini",
            llmAPIKey: "sk-must-not-leak",
            lockedScopes: ["providers"]
        )
        #expect(withSecret.encodeSetupURL() == nil)

        let clean = VoxtProvisioningProfile(
            organization: "Acme",
            llmBaseURL: "https://gw.acme.example/v1",
            llmModel: "gpt-4.1-mini",
            dictionaryTerms: ["Acme"]
        )
        let url = try #require(clean.encodeSetupURL())
        let parsed = try #require(VoxtProvisioningProfile.parseSetupURL(url))
        #expect(parsed.organization == "Acme")
        #expect(parsed.llmBaseURL == "https://gw.acme.example/v1")
        #expect(parsed.llmModel == "gpt-4.1-mini")
        #expect(parsed.dictionaryTerms == ["Acme"])
        #expect(parsed.llmAPIKey == nil)
        #expect(parsed.lockedScopes == nil)
        #expect(parsed.disableICloudSync == nil)

        let plistXML = VoxtProvisioningProfile.sampleMDMPlistXML
        #expect(plistXML.contains("<plist"))
        #expect(plistXML.contains("organization"))
        #expect(plistXML.contains("lockedScopes"))
        #expect(plistXML.contains("disableICloudSync"))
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
