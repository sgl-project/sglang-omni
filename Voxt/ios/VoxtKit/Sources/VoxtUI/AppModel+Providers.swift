import Foundation
import VoxtKit

@MainActor
extension AppModel {
    // MARK: - Unified Providers Hub (Single Source of Truth, Multi-Account & Custom OpenAI-Compatible)

    /// Returns all currently configured provider accounts/instances:
    /// merges explicit `settings.providerAccounts` with legacy single-slot Keychain keys
    /// and existing custom profiles so upgrading users immediately see every configured service.
    public var configuredProviderAccounts: [ProviderAccount] {
        var result = settings.providerAccounts
        var seenIDs = Set(result.map(\.id))

        // 1. Hydrate legacy ChatGPT (Codex) default account if signed in via Keychain.
        if !seenIDs.contains("codex"), !codexKeychainItem.isEmpty {
            result.insert(
                ProviderAccount(
                    id: "codex",
                    providerID: "codex",
                    email: codexEmail,
                    supportsSpeech: false,
                    supportsLanguage: true,
                    credentialRef: ProviderCredentialRef(
                        credID: KeyAccount.languageModel("codex"),
                        kind: "oauth_token",
                        syncPolicy: .deviceLocal
                    )
                ),
                at: 0
            )
            seenIDs.insert("codex")
        }

        // 2. Hydrate legacy built-in API providers that already have a Keychain key saved.
        for entry in AIProviderCatalog.apiProviders where !entry.keyOptional {
            guard !seenIDs.contains(entry.id) else { continue }
            if !providerKey(for: entry).isEmpty {
                let llmProfile = entry.llmPresetID.flatMap { id in
                    settings.savedLanguageModels.first(where: { $0.id == id })
                }
                let speechProfile = entry.speechPresetID.flatMap { id in
                    settings.savedSpeechServices.first(where: { $0.id == id })
                }
                let credID = entry.llmPresetID.map(KeyAccount.languageModel)
                    ?? entry.speechPresetID.map(KeyAccount.speech)
                    ?? "llm.\(entry.id)"
                result.append(
                    ProviderAccount(
                        id: entry.id,
                        providerID: entry.id,
                        label: llmProfile?.label.isEmpty == false ? (llmProfile?.label ?? "") : (speechProfile?.label ?? ""),
                        llmBaseURL: llmProfile?.endpoint ?? "",
                        speechEndpoint: speechProfile?.endpoint ?? "",
                        appID: speechProfile?.appID ?? "",
                        supportsSpeech: entry.speechPresetID != nil,
                        supportsLanguage: entry.llmPresetID != nil,
                        credentialRef: ProviderCredentialRef(
                            credID: credID,
                            kind: "api_key",
                            syncPolicy: .syncedVault
                        )
                    )
                )
                seenIDs.insert(entry.id)
            }
        }

        // 3. Hydrate any existing custom OpenAI-compatible profiles (`custom`, `custom-2`, ...).
        let customLLMs = settings.savedLanguageModels.filter { SavedProviderProfile.isCustomID($0.id) }
        let customSpeech = settings.savedSpeechServices.filter { SavedProviderProfile.isCustomID($0.id) }
        var customIDs: [String] = []
        for p in customLLMs where !customIDs.contains(p.id) { customIDs.append(p.id) }
        for p in customSpeech where !customIDs.contains(p.id) { customIDs.append(p.id) }
        for cid in customIDs where !seenIDs.contains(cid) {
            let lp = customLLMs.first(where: { $0.id == cid })
            let sp = customSpeech.first(where: { $0.id == cid })
            let hasEndpoint = !(lp?.endpoint.isEmpty ?? true) || !(sp?.endpoint.isEmpty ?? true)
            let hasKey = !(keys.key(KeyAccount.languageModel(cid)) ?? "").isEmpty
                || !(keys.key(KeyAccount.speech(cid)) ?? "").isEmpty
            guard hasEndpoint || hasKey else { continue }
            result.append(
                ProviderAccount(
                    id: cid,
                    providerID: "custom",
                    label: (lp?.label.isEmpty == false ? lp?.label : sp?.label) ?? "",
                    llmBaseURL: lp?.endpoint ?? "",
                    speechEndpoint: sp?.endpoint ?? "",
                    appID: sp?.appID ?? "",
                    supportsSpeech: sp != nil,
                    supportsLanguage: lp != nil || sp == nil,
                    credentialRef: ProviderCredentialRef(
                        credID: KeyAccount.languageModel(cid),
                        kind: "api_key",
                        syncPolicy: .syncedVault
                    )
                )
            )
            seenIDs.insert(cid)
        }

        return result
    }

    /// All configured ChatGPT (`codex` / `codex-2`...) OAuth accounts.
    public var configuredCodexAccounts: [ProviderAccount] {
        configuredProviderAccounts.filter { $0.providerID == "codex" }
    }

    /// True when the active speech engine is usable (local engines always pass; remote requires a configured account or key).
    public var isActiveSpeechModelConfigured: Bool {
        guard settings.speech.engine == .remote else { return true }
        let activeSlot = settings.speech.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !activeSlot.isEmpty else { return false }
        if configuredSpeechAccounts.contains(where: { speechSlotID(for: $0) == activeSlot }) {
            return true
        }
        let key = keys.key(KeyAccount.speech(activeSlot))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return !key.isEmpty
    }

    /// True when cleanup is off, local cleanup is active, or the active remote language slot has a configured account or key.
    public var isActiveLanguageModelConfigured: Bool {
        guard settings.transcribe.cleanup, !settings.speech.localCleanup else { return true }
        let activeSlot = settings.languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !activeSlot.isEmpty else { return false }
        if configuredLanguageAccounts.contains(where: { llmSlotID(for: $0) == activeSlot }) {
            return true
        }
        let key = keys.key(KeyAccount.languageModel(activeSlot))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return !key.isEmpty
    }

    /// Single source of truth for whether a model ID is a speech candidate for `account`.
    /// Speech-only custom providers accept explicit model IDs even without English ASR keywords.
    private static func isSpeechModelCandidate(
        _ modelID: String,
        for account: ProviderAccount,
        canonical: String
    ) -> Bool {
        let trimmed = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if canonical == "custom" && !account.supportsLanguage {
            return true
        }
        return ProviderModelDiscovery.isSupportedSpeechModel(trimmed, forProvider: canonical)
    }

    /// Configured accounts ready for remote Speech recognition.
    public var configuredSpeechAccounts: [ProviderAccount] {
        configuredProviderAccounts.filter { account in
            guard account.supportsSpeech, speechSlotID(for: account) != nil else { return false }
            let entry = catalogEntry(for: account)
            if entry?.keyOptional == true || account.providerID == "custom" {
                return true
            }
            return !accountKey(for: account).isEmpty
        }
    }

    /// Configured accounts ready for Language models (cleanup, translation, rewrite, summaries).
    public var configuredLanguageAccounts: [ProviderAccount] {
        configuredProviderAccounts.filter { account in
            guard account.supportsLanguage, llmSlotID(for: account) != nil else { return false }
            let entry = catalogEntry(for: account)
            if entry?.keyOptional == true || account.providerID == "custom" {
                return true
            }
            return !accountKey(for: account).isEmpty
        }
    }

    /// Catalog entries that do not yet have any configured account (shown in `Available` section).
    public var availableProviderEntries: [AIProviderEntry] {
        let configuredBrandIDs = Set(configuredProviderAccounts.map(\.providerID))
        return AIProviderCatalog.allEntries().filter { !configuredBrandIDs.contains($0.id) }
    }

    public func catalogEntry(for account: ProviderAccount) -> AIProviderEntry? {
        AIProviderCatalog.entry(id: account.providerID)
    }

    public func llmSlotID(for account: ProviderAccount) -> String? {
        if account.providerID == "custom" {
            return account.supportsLanguage ? account.id : nil
        }
        let entry = AIProviderCatalog.entry(id: account.providerID)
        return account.llmSlotID(canonicalLLMPreset: entry?.llmPresetID)
    }

    public func speechSlotID(for account: ProviderAccount) -> String? {
        if account.providerID == "custom" {
            return account.supportsSpeech ? account.id : nil
        }
        let entry = AIProviderCatalog.entry(id: account.providerID)
        return account.speechSlotID(canonicalSpeechPreset: entry?.speechPresetID)
    }

    public func accountDisplayName(_ account: ProviderAccount) -> String {
        let trimmedLabel = account.label.trimmingCharacters(in: .whitespacesAndNewlines)
        if account.providerID == "custom" {
            if !trimmedLabel.isEmpty { return trimmedLabel }
            if let host = URL(string: account.llmBaseURL.isEmpty ? account.speechEndpoint : account.llmBaseURL)?.host,
               !host.isEmpty {
                return host
            }
            return L("Custom (OpenAI-compatible)")
        }
        let brand = AIProviderCatalog.entry(id: account.providerID).map(AIProviderCatalog.localizedDisplayName(for:)) ?? account.providerID
        if !trimmedLabel.isEmpty {
            return "\(brand) (\(trimmedLabel))"
        }
        if account.providerID == "codex", !account.email.isEmpty {
            let sameCount = configuredProviderAccounts.filter { $0.providerID == "codex" }.count
            return sameCount > 1 ? "ChatGPT (\(account.email))" : brand
        }
        if let n = SavedProviderProfile.slotNumber(for: account.id) {
            return "\(brand) #\(n)"
        }
        return brand
    }

    public func accountFaviconURL(_ account: ProviderAccount) -> URL? {
        if let entry = AIProviderCatalog.entry(id: account.providerID) {
            return entry.faviconURL
        }
        let raw = account.llmBaseURL.isEmpty ? account.speechEndpoint : account.llmBaseURL
        return VoxtConnectorDirectory.faviconURL(endpoint: raw)
    }

    public func accountGlyph(_ account: ProviderAccount) -> String {
        if let entry = AIProviderCatalog.entry(id: account.providerID) {
            return entry.glyph
        }
        let name = accountDisplayName(account).trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? "AI" : String(name.prefix(2)).uppercased()
    }

    /// Reads the effective credential stored in Keychain for a specific `ProviderAccount`.
    public func accountKey(for account: ProviderAccount) -> String {
        if let llmSlot = llmSlotID(for: account),
           let val = keys.key(KeyAccount.languageModel(llmSlot))?.trimmingCharacters(in: .whitespacesAndNewlines),
           !val.isEmpty {
            return val
        }
        if let speechSlot = speechSlotID(for: account),
           let val = keys.key(KeyAccount.speech(speechSlot))?.trimmingCharacters(in: .whitespacesAndNewlines),
           !val.isEmpty {
            return val
        }
        return ""
    }

    /// Reads the effective API key for a brand entry (default slot), falling back across paired accounts.
    public func providerKey(for entry: AIProviderEntry) -> String {
        if let llmID = entry.llmPresetID,
           let val = keys.key(KeyAccount.languageModel(llmID))?.trimmingCharacters(in: .whitespacesAndNewlines),
           !val.isEmpty {
            return val
        }
        if let speechID = entry.speechPresetID,
           let val = keys.key(KeyAccount.speech(speechID))?.trimmingCharacters(in: .whitespacesAndNewlines),
           !val.isEmpty {
            return val
        }
        return ""
    }

    public func isProviderConfigured(_ entry: AIProviderEntry) -> Bool {
        configuredProviderAccounts.contains { $0.providerID == entry.id }
    }

    /// Saves or updates a `ProviderAccount` and synchronizes its Keychain credential across
    /// BOTH `llm.<slot>` and `asr.<slot>` when dual-capability, plus projects into
    /// `savedLanguageModels` / `savedSpeechServices` for backward-compatible pipeline execution.
    @discardableResult
    public func saveProviderAccount(_ account: ProviderAccount, apiKey: String? = nil) -> OSStatus? {
        guard !isScopeLocked(.providers) else { return nil }
        var updated = account
        let llmSlot = llmSlotID(for: updated)
        let speechSlot = speechSlotID(for: updated)
        if updated.credentialRef == nil {
            let credID = llmSlot.map(KeyAccount.languageModel) ?? speechSlot.map(KeyAccount.speech) ?? "llm.\(updated.id)"
            let isOAuth = updated.providerID == "codex"
            updated.credentialRef = ProviderCredentialRef(
                credID: credID,
                kind: isOAuth ? "oauth_token" : "api_key",
                syncPolicy: isOAuth ? .deviceLocal : .syncedVault
            )
        }

        var firstError: OSStatus?
        if let apiKey {
            let trimmed = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
            let existingLLM = llmSlot.flatMap { keys.key(KeyAccount.languageModel($0))?.trimmingCharacters(in: .whitespacesAndNewlines) } ?? ""
            let existingASR = speechSlot.flatMap { keys.key(KeyAccount.speech($0))?.trimmingCharacters(in: .whitespacesAndNewlines) } ?? ""
            let preserveDistinctASRKey = llmSlot != nil
                && speechSlot != nil
                && !existingLLM.isEmpty
                && !existingASR.isEmpty
                && existingLLM != existingASR
                && trimmed == existingLLM
            if let llmSlot {
                if let err = saveKey(trimmed, for: KeyAccount.languageModel(llmSlot)), firstError == nil {
                    firstError = err
                }
            }
            if let speechSlot, !preserveDistinctASRKey {
                if let err = saveKey(trimmed, for: KeyAccount.speech(speechSlot)), firstError == nil {
                    firstError = err
                }
            }
        }

        if let idx = settings.providerAccounts.firstIndex(where: { $0.id == updated.id }) {
            settings.providerAccounts[idx] = updated
        } else {
            settings.providerAccounts.append(updated)
        }

        // Project into legacy saved profiles so active execution, Keyboard, and `.voxtlibrary` stay 100% aligned.
        if let llmSlot {
            let existing = settings.savedLanguageModels.first(where: { $0.id == llmSlot })
            let canonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
            let defaultModel = presets.first(where: { $0.id == canonical })?.defaultModel ?? ""
            let resolvedModel: String = {
                let existingModel = existing?.model.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                if !existingModel.isEmpty,
                   updated.enabledModels.isEmpty || updated.enabledModels.contains(existingModel) {
                    return existingModel
                }
                if !defaultModel.isEmpty,
                   updated.enabledModels.isEmpty || updated.enabledModels.contains(defaultModel) {
                    return defaultModel
                }
                if let firstEnabled = updated.enabledModels.first(where: {
                    let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
                    return !trimmed.isEmpty && ProviderModelDiscovery.isLikelyLanguageModel(trimmed)
                }) {
                    return firstEnabled.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                if let firstCustom = updated.customModelIDs.first(where: {
                    let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
                    return !trimmed.isEmpty && ProviderModelDiscovery.isLikelyLanguageModel(trimmed)
                }) {
                    return firstCustom.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                return defaultModel
            }()
            let profile = SavedProviderProfile(
                id: llmSlot,
                preset: canonical,
                label: updated.label,
                endpoint: updated.llmBaseURL,
                model: resolvedModel
            )
            let isActive = settings.languageModel.preset == llmSlot
            settings.upsertSavedLanguageModel(profile, activate: isActive)
        }
        if let speechSlot {
            let existing = settings.savedSpeechServices.first(where: { $0.id == speechSlot })
            let canonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
            let defaultModel = speechPresets.first(where: { $0.id == canonical })?.defaultModel ?? ""
            let effectiveEP = updated.effectiveSpeechEndpoint
            let hasEnabledSpeech = updated.enabledModels.contains(where: { Self.isSpeechModelCandidate($0, for: updated, canonical: canonical) })
            let resolvedModel: String = {
                let existingModel = existing?.model.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                if !existingModel.isEmpty,
                   updated.enabledModels.isEmpty || updated.enabledModels.contains(existingModel) || !hasEnabledSpeech {
                    return existingModel
                }
                if !defaultModel.isEmpty,
                   updated.enabledModels.isEmpty || updated.enabledModels.contains(defaultModel) || !hasEnabledSpeech {
                    return defaultModel
                }
                if let firstSpeech = updated.enabledModels.first(where: {
                    Self.isSpeechModelCandidate($0, for: updated, canonical: canonical)
                }) {
                    return firstSpeech.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                if !updated.supportsLanguage,
                   let firstEnabled = updated.enabledModels.first(where: {
                       Self.isSpeechModelCandidate($0, for: updated, canonical: canonical)
                   }) {
                    return firstEnabled.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                if let firstCustomSpeech = updated.customModelIDs.first(where: {
                    Self.isSpeechModelCandidate($0, for: updated, canonical: canonical)
                }) {
                    return firstCustomSpeech.trimmingCharacters(in: .whitespacesAndNewlines)
                }
                return defaultModel
            }()
            let profile = SavedProviderProfile(
                id: speechSlot,
                preset: canonical,
                label: updated.label,
                endpoint: effectiveEP,
                model: resolvedModel,
                appID: updated.appID
            )
            let isActive = settings.speech.preset == speechSlot
            settings.upsertSavedSpeechService(profile, activate: isActive)
        }

        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
        return firstError
    }

    /// Creates a new default or numbered (`<id>-2`, `<id>-3`) account for any built-in API provider.
    @discardableResult
    public func createProviderAccount(
        for entry: AIProviderEntry,
        label: String = "",
        apiKey: String,
        llmBaseURL: String = "",
        speechEndpoint: String = "",
        appID: String = ""
    ) -> (account: ProviderAccount, error: OSStatus?) {
        let existingIDs = Set(configuredProviderAccounts.map(\.id))
        let slotID = SavedProviderProfile.nextSlotID(base: entry.id, existingIDs: existingIDs)
        let account = ProviderAccount(
            id: slotID,
            providerID: entry.id,
            label: label.trimmingCharacters(in: .whitespacesAndNewlines),
            llmBaseURL: llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines),
            speechEndpoint: speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines),
            appID: appID.trimmingCharacters(in: .whitespacesAndNewlines),
            supportsSpeech: entry.speechPresetID != nil,
            supportsLanguage: entry.llmPresetID != nil
        )
        let err = saveProviderAccount(account, apiKey: apiKey)
        return (account, err)
    }

    /// Creates a new custom OpenAI-compatible gateway (`custom`, `custom-2`, ...).
    @discardableResult
    public func createCustomOpenAICompatibleAccount(
        label: String,
        llmBaseURL: String,
        speechEndpoint: String = "",
        apiKey: String = "",
        supportsSpeech: Bool = false,
        supportsLanguage: Bool = true
    ) -> (account: ProviderAccount, error: OSStatus?) {
        var existingIDs = Set(configuredProviderAccounts.map(\.id))
        for p in settings.savedLanguageModels { existingIDs.insert(p.id) }
        for p in settings.savedSpeechServices { existingIDs.insert(p.id) }
        let slotID = SavedProviderProfile.nextCustomID(existingIDs: existingIDs)
        let account = ProviderAccount(
            id: slotID,
            providerID: "custom",
            label: label.trimmingCharacters(in: .whitespacesAndNewlines),
            llmBaseURL: llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines),
            speechEndpoint: speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines),
            supportsSpeech: supportsSpeech,
            supportsLanguage: supportsLanguage || !supportsSpeech
        )
        let err = saveProviderAccount(account, apiKey: apiKey)
        return (account, err)
    }

    /// Recomputes and diffs the `@Observable` `providerStore` snapshot from current `(settings, keys)`.
    public func syncProviderStore() {
        guard !isSyncingProviderStore else { return }
        isSyncingProviderStore = true
        defer { isSyncingProviderStore = false }
        let snapshot = ProviderModelStore.Snapshot(
            accounts: configuredProviderAccounts,
            speechAccounts: configuredSpeechAccounts,
            languageAccounts: configuredLanguageAccounts,
            validRecentSpeechRefs: validRecentSpeechModelRefs(),
            validRecentLanguageRefs: validRecentLanguageModelRefs(),
            isActiveSpeechConfigured: isActiveSpeechModelConfigured,
            isActiveLanguageConfigured: isActiveLanguageModelConfigured,
            activeSpeechDisplayName: speechDisplayName,
            activeLanguageDisplayName: llmDisplayName,
            speechLongOverrideLabel: speechLongOverrideLabel,
            summaryLLMOverrideLabel: summaryLLMOverrideLabel
        )
        providerStore.send(.syncSnapshot(snapshot))
    }

    /// Removes a configured provider account and clears ALL owned Keychain credential(s),
    /// saved profiles, active slots, overrides, and stale recents/pins (zero silent fallback).
    public func removeProviderAccount(id: String) {
        guard !isScopeLocked(.providers) else { return }
        guard let account = configuredProviderAccounts.first(where: { $0.id == id }) else { return }
        let owned = ProviderModelStore.allOwnedSlots(for: account)
        let wasActivelyUsingSpeech = settings.speech.engine == .remote && (
            owned.speechSlots.contains(settings.speech.preset)
                || owned.speechSlots.contains(settings.activeSpeechServiceID)
        )
        let wasActivelyUsingLanguage = settings.transcribe.cleanup && !settings.speech.localCleanup && (
            owned.llmSlots.contains(settings.languageModel.preset)
                || owned.llmSlots.contains(settings.activeLanguageModelID)
        )

        for credID in owned.credentialIDs {
            _ = saveKey("", for: credID)
        }
        for llmSlot in owned.llmSlots {
            _ = settings.removeSavedLanguageModel(id: llmSlot)
        }
        for speechSlot in owned.speechSlots {
            _ = settings.removeSavedSpeechService(id: speechSlot)
        }
        settings.providerAccounts.removeAll { $0.id == id }

        if owned.speechSlots.contains(settings.speech.preset) || owned.speechSlots.contains(settings.activeSpeechServiceID) {
            settings.activeSpeechServiceID = ""
            settings.speech.preset = ""
            settings.speech.endpoint = ""
            settings.speech.model = ""
            settings.speech.appID = ""
        }
        if owned.llmSlots.contains(settings.languageModel.preset) || owned.llmSlots.contains(settings.activeLanguageModelID) {
            settings.activeLanguageModelID = ""
            settings.languageModel = AppSettings.LanguageModel(preset: "")
        }
        if let longOv = settings.speechLongOverride,
           longOv.accountID == id || owned.speechSlots.contains(longOv.slotID) {
            settings.speechLongOverride = nil
        }
        if let sumOv = settings.summaryLLMOverride,
           sumOv.accountID == id || owned.llmSlots.contains(sumOv.slotID) {
            settings.summaryLLMOverride = nil
        }
        pruneStaleModelRefs()
        syncProviderStore()
        if wasActivelyUsingSpeech {
            pendingModelReselection = .speech
        } else if wasActivelyUsingLanguage {
            pendingModelReselection = .language
        }
        if account.providerID == "codex" {
            Task { await refreshCodexAuthStatus() }
        }
        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
    }

    /// Legacy convenience wrapper kept for backward-compatible unit tests & callers.
    @discardableResult
    public func saveProviderKey(_ key: String, for entry: AIProviderEntry) -> OSStatus? {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            removeProviderAccount(id: entry.id)
            return nil
        }
        let existing = configuredProviderAccounts.first(where: { $0.id == entry.id })
            ?? ProviderAccount(
                id: entry.id,
                providerID: entry.id,
                supportsSpeech: entry.speechPresetID != nil,
                supportsLanguage: entry.llmPresetID != nil
            )
        return saveProviderAccount(existing, apiKey: trimmed)
    }

    /// Count of configured external provider accounts (shown on Settings → Providers row).
    public var configuredProviderAccountsCount: Int {
        configuredProviderAccounts.count
    }

    public func providerKeyURL(for entry: AIProviderEntry) -> URL? {
        if let llmID = entry.llmPresetID,
           let raw = presets.first(where: { $0.id == llmID })?.keyURL,
           let url = URL(string: raw) {
            return url
        }
        if let speechID = entry.speechPresetID,
           let raw = speechPresets.first(where: { $0.id == speechID })?.keyURL,
           let url = URL(string: raw) {
            return url
        }
        return nil
    }

    // MARK: - 3-Layer Model Catalog Curation, Pinning & Recents

    public static func modelRefKey(accountID: String, modelID: String) -> String {
        "\(accountID)::\(modelID)"
    }

    public static func parseModelRefKey(_ key: String) -> (accountID: String, modelID: String)? {
        guard let range = key.range(of: "::") else { return nil }
        return (String(key[..<range.lowerBound]), String(key[range.upperBound...]))
    }

    /// Single memoized source of truth (`useMemo`-style) for an account's Layer 2/Layer 3 model catalog.
    /// Eliminates repeated `URLComponents`, token filtering, and regex/sorting work across all providers.
    func resolvedAccountCatalog(for account: ProviderAccount) -> AccountCatalogSnapshot {
        let speechSlot = speechSlotID(for: account)
        let llmSlot = llmSlotID(for: account)
        let speechCanonical = speechSlot.map(SavedProviderProfile.canonicalPreset(for:))
        let llmCanonical = llmSlot.map(SavedProviderProfile.canonicalPreset(for:))
        let speechPreset = speechCanonical.flatMap { id in speechPresets.first(where: { $0.id == id }) }
        let llmPreset = llmCanonical.flatMap { id in presets.first(where: { $0.id == id }) }
        let savedSpeechModel = speechSlot.flatMap { slot in
            settings.savedSpeechServices.first(where: { $0.id == slot })?.model
        } ?? ""
        let savedLanguageModel = llmSlot.flatMap { slot in
            settings.savedLanguageModels.first(where: { $0.id == slot })?.model
        } ?? ""

        let key = AccountCatalogCacheKey(
            accountID: account.id,
            providerID: account.providerID,
            supportsSpeech: account.supportsSpeech,
            supportsLanguage: account.supportsLanguage,
            llmBaseURL: account.llmBaseURL,
            speechEndpoint: account.speechEndpoint,
            customModelIDs: account.customModelIDs,
            enabledModels: account.enabledModels,
            savedSpeechModel: savedSpeechModel,
            savedLanguageModel: savedLanguageModel,
            discoveryCacheRevision: ProviderModelDiscovery.cacheRevision,
            defaultsID: ObjectIdentifier(defaults),
            presetSpeechDefault: speechPreset?.defaultModel ?? "",
            presetSpeechModelsCount: speechPreset?.models?.count ?? 0,
            presetLanguageDefault: llmPreset?.defaultModel ?? "",
            presetLanguageModelsCount: llmPreset?.models?.count ?? 0
        )

        if let cached = accountCatalogCache[account.id], cached.key == key {
            return cached.value
        }

        let cachedBase = discoveryBaseURL(for: account)
        let cachedModels = cachedBase.isEmpty
            ? nil
            : ProviderModelDiscovery.cachedModels(for: cachedBase, defaults: defaults)

        let speechModels: [String] = {
            guard let canonical = speechCanonical else { return [] }
            let presetList = speechPreset?.models ?? []
            let presetSpeechSet = Set(presetList)
            let liveSpeechModels: [String] = {
                guard let cachedModels else { return [] }
                var seenLive = Set<String>()
                var out: [String] = []
                for m in cachedModels where !m.isEmpty && seenLive.insert(m).inserted {
                    if Self.isSpeechModelCandidate(m, for: account, canonical: canonical) {
                        out.append(m)
                    }
                }
                return out
            }()
            if !liveSpeechModels.isEmpty {
                let liveSpeechSet = Set(liveSpeechModels)
                var list = liveSpeechModels
                var seen = liveSpeechSet
                if !savedSpeechModel.isEmpty,
                   Self.isSpeechModelCandidate(savedSpeechModel, for: account, canonical: canonical),
                   (!presetSpeechSet.contains(savedSpeechModel) || liveSpeechSet.contains(savedSpeechModel)),
                   seen.insert(savedSpeechModel).inserted {
                    list.insert(savedSpeechModel, at: 0)
                }
                for custom in account.customModelIDs where !custom.isEmpty && !presetSpeechSet.contains(custom) && seen.insert(custom).inserted {
                    if Self.isSpeechModelCandidate(custom, for: account, canonical: canonical) {
                        list.append(custom)
                    }
                }
                let defaultModel = liveSpeechSet.contains(speechPreset?.defaultModel ?? "") ? speechPreset?.defaultModel : nil
                return ProviderModelDiscovery.prioritizeCanonicalModels(list, defaultModel: defaultModel)
            }
            var list = presetList
            var seen = Set(list)
            if !savedSpeechModel.isEmpty,
               Self.isSpeechModelCandidate(savedSpeechModel, for: account, canonical: canonical),
               seen.insert(savedSpeechModel).inserted {
                list.insert(savedSpeechModel, at: 0)
            }
            for custom in account.customModelIDs where !custom.isEmpty && seen.insert(custom).inserted {
                if Self.isSpeechModelCandidate(custom, for: account, canonical: canonical) {
                    list.append(custom)
                }
            }
            return ProviderModelDiscovery.prioritizeCanonicalModels(list, defaultModel: speechPreset?.defaultModel)
        }()

        let languageModels: [String] = {
            guard llmCanonical != nil else { return [] }
            let presetList = llmPreset?.models ?? []
            let presetLanguageSet = Set(presetList)
            let liveLanguageModels: [String] = {
                guard let cachedModels else { return [] }
                var seenLive = Set<String>()
                var out: [String] = []
                for m in cachedModels where !m.isEmpty && seenLive.insert(m).inserted {
                    if !account.supportsSpeech || ProviderModelDiscovery.isLikelyLanguageModel(m) {
                        out.append(m)
                    }
                }
                return out
            }()
            if !liveLanguageModels.isEmpty {
                let liveLanguageSet = Set(liveLanguageModels)
                var list = liveLanguageModels
                var seen = liveLanguageSet
                if !savedLanguageModel.isEmpty,
                   (!presetLanguageSet.contains(savedLanguageModel) || liveLanguageSet.contains(savedLanguageModel)),
                   seen.insert(savedLanguageModel).inserted {
                    list.insert(savedLanguageModel, at: 0)
                }
                for custom in account.customModelIDs where !custom.isEmpty && !presetLanguageSet.contains(custom) && seen.insert(custom).inserted {
                    if !account.supportsSpeech || ProviderModelDiscovery.isLikelyLanguageModel(custom) {
                        list.append(custom)
                    }
                }
                let defaultModel = liveLanguageSet.contains(llmPreset?.defaultModel ?? "") ? llmPreset?.defaultModel : nil
                return ProviderModelDiscovery.prioritizeCanonicalModels(list, defaultModel: defaultModel)
            }
            var list = presetList
            var seen = Set(list)
            if !savedLanguageModel.isEmpty, seen.insert(savedLanguageModel).inserted {
                list.insert(savedLanguageModel, at: 0)
            }
            for custom in account.customModelIDs where !custom.isEmpty && seen.insert(custom).inserted {
                if !account.supportsSpeech || ProviderModelDiscovery.isLikelyLanguageModel(custom) {
                    list.append(custom)
                }
            }
            return ProviderModelDiscovery.prioritizeCanonicalModels(list, defaultModel: llmPreset?.defaultModel)
        }()

        let enabledSpeech: [String]
        let enabledLanguage: [String]
        let enabledIDSet: Set<String>
        if account.enabledModels.isEmpty {
            enabledSpeech = Array(speechModels.prefix(4))
            enabledLanguage = Array(languageModels.prefix(4))
            var defaultsSet = Set<String>()
            if account.supportsSpeech { defaultsSet.formUnion(enabledSpeech) }
            if account.supportsLanguage { defaultsSet.formUnion(enabledLanguage) }
            enabledIDSet = defaultsSet
        } else {
            let allowed = Set(account.enabledModels)
            let filteredSpeech = speechModels.filter { allowed.contains($0) }
            enabledSpeech = filteredSpeech.isEmpty ? Array(speechModels.prefix(2)) : filteredSpeech
            let filteredLang = languageModels.filter { allowed.contains($0) }
            enabledLanguage = filteredLang.isEmpty ? Array(languageModels.prefix(2)) : filteredLang
            enabledIDSet = allowed
        }

        var uniqueEnabled = Set<String>()
        if account.supportsSpeech { uniqueEnabled.formUnion(enabledSpeech) }
        if account.supportsLanguage { uniqueEnabled.formUnion(enabledLanguage) }
        let enabledCount = max(uniqueEnabled.count, (account.supportsSpeech || account.supportsLanguage) ? 1 : 0)

        var uniqueCatalog = Set<String>()
        if account.supportsSpeech { uniqueCatalog.formUnion(speechModels) }
        if account.supportsLanguage { uniqueCatalog.formUnion(languageModels) }
        let totalCatalogCount = uniqueCatalog.count

        let snapshot = AccountCatalogSnapshot(
            speechModels: speechModels,
            languageModels: languageModels,
            enabledSpeechModels: enabledSpeech,
            enabledLanguageModels: enabledLanguage,
            enabledIDSet: enabledIDSet,
            enabledCount: enabledCount,
            totalCatalogCount: totalCatalogCount
        )
        if accountCatalogCache.count >= 64 {
            accountCatalogCache.removeAll(keepingCapacity: true)
        }
        accountCatalogCache[account.id] = (key, snapshot)
        return snapshot
    }

    /// Full Layer 2 Speech catalog for a provider account (preset models + saved + cached live models + custom).
    public func suggestedSpeechModels(for account: ProviderAccount) -> [String] {
        resolvedAccountCatalog(for: account).speechModels
    }

    /// Full Layer 2 Language catalog for a provider account (preset models + saved + cached live models + custom).
    public func suggestedLanguageModels(for account: ProviderAccount) -> [String] {
        resolvedAccountCatalog(for: account).languageModels
    }

    /// Resolves the first HTTP(S)/loopback models-capable URL for either a Speech or Language account.
    public func discoveryBaseURL(for account: ProviderAccount, override: String? = nil) -> String {
        let llmCanonical = llmSlotID(for: account).map(SavedProviderProfile.canonicalPreset(for:)) ?? account.providerID
        let speechCanonical = speechSlotID(for: account).map(SavedProviderProfile.canonicalPreset(for:)) ?? account.providerID
        let llmPresetBase = llmSlotID(for: account) != nil ? (presets.first(where: { $0.id == llmCanonical })?.baseURL ?? "") : ""
        let speechPreset = speechSlotID(for: account) != nil ? speechPresets.first(where: { $0.id == speechCanonical }) : nil
        let candidates = [
            override ?? "",
            account.llmBaseURL,
            account.speechEndpoint,
            llmPresetBase,
            speechPreset?.restEndpoint ?? "",
            speechPreset?.endpoint ?? "",
        ]
        for raw in candidates {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, ProviderModelDiscovery.modelsEndpointURL(from: trimmed) != nil {
                return trimmed
            }
        }
        return ""
    }

    /// Curated Layer 3 enabled Speech models for an account (smart defaults when user hasn't curated yet).
    public func enabledSpeechModels(for account: ProviderAccount) -> [String] {
        resolvedAccountCatalog(for: account).enabledSpeechModels
    }

    /// Curated Layer 3 enabled Language models for an account (smart defaults when user hasn't curated yet).
    public func enabledLanguageModels(for account: ProviderAccount) -> [String] {
        resolvedAccountCatalog(for: account).enabledLanguageModels
    }

    /// Count of enabled models shown on Layer 1 `Providers & Accounts` row.
    public func enabledModelCount(for account: ProviderAccount) -> Int {
        resolvedAccountCatalog(for: account).enabledCount
    }

    /// Total selectable catalog models (live discovered list when available, otherwise fallback presets).
    public func totalCatalogModelCount(for account: ProviderAccount) -> Int {
        resolvedAccountCatalog(for: account).totalCatalogCount
    }

    /// Precomputes the effective enabled model ID set once so large catalogs perform O(1) lookups per row.
    public func enabledModelIDSet(
        for account: ProviderAccount,
        speechModels: [String]? = nil,
        languageModels: [String]? = nil
    ) -> Set<String> {
        if speechModels == nil && languageModels == nil {
            return resolvedAccountCatalog(for: account).enabledIDSet
        }
        if !account.enabledModels.isEmpty {
            return Set(account.enabledModels)
        }
        var defaultsSet = Set<String>()
        if account.supportsSpeech {
            let speech = speechModels ?? resolvedAccountCatalog(for: account).speechModels
            defaultsSet.formUnion(speech.prefix(4))
        }
        if account.supportsLanguage {
            let language = languageModels ?? resolvedAccountCatalog(for: account).languageModels
            defaultsSet.formUnion(language.prefix(4))
        }
        return defaultsSet
    }

    public func isModelEnabled(_ modelID: String, on account: ProviderAccount) -> Bool {
        resolvedAccountCatalog(for: account).enabledIDSet.contains(modelID)
    }

    public func setModelEnabled(_ enabled: Bool, modelID: String, accountID: String) {
        let cleanModel = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanModel.isEmpty,
              let account = configuredProviderAccounts.first(where: { $0.id == accountID }) else { return }
        var updated = account
        if updated.enabledModels.isEmpty {
            updated.enabledModels = Array(Set(
                Array(suggestedSpeechModels(for: account).prefix(4))
                    + Array(suggestedLanguageModels(for: account).prefix(4))
            )).sorted()
        }
        if enabled {
            if !updated.enabledModels.contains(cleanModel) {
                updated.enabledModels.append(cleanModel)
            }
        } else {
            updated.enabledModels.removeAll { $0 == cleanModel }
            if let llmSlot = llmSlotID(for: updated),
               let idx = settings.savedLanguageModels.firstIndex(where: { $0.id == llmSlot }),
               settings.savedLanguageModels[idx].model == cleanModel {
                let fallback = updated.enabledModels.first(where: {
                    let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
                    return !trimmed.isEmpty && ProviderModelDiscovery.isLikelyLanguageModel(trimmed)
                }) ?? ""
                settings.savedLanguageModels[idx].model = fallback
                if settings.languageModel.preset == llmSlot {
                    settings.languageModel.model = fallback
                }
            }
            if let speechSlot = speechSlotID(for: updated),
               let idx = settings.savedSpeechServices.firstIndex(where: { $0.id == speechSlot }),
               settings.savedSpeechServices[idx].model == cleanModel {
                let speechCanonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
                let fallback = updated.enabledModels.first(where: {
                    Self.isSpeechModelCandidate($0, for: updated, canonical: speechCanonical)
                }) ?? ""
                settings.savedSpeechServices[idx].model = fallback
                if settings.speech.preset == speechSlot {
                    settings.speech.model = fallback
                }
            }
        }
        _ = saveProviderAccount(updated)
        if !enabled {
            pruneStaleModelRefs()
            saveNow()
            objectWillChange.send()
        }
    }

    /// Resolves the model ID used when testing a language provider account independently
    /// of whichever provider is currently active globally.
    public func resolvedTestLanguageModelID(for account: ProviderAccount, preferredModel: String? = nil) -> String {
        if let preferred = preferredModel?.trimmingCharacters(in: .whitespacesAndNewlines), !preferred.isEmpty {
            return preferred
        }
        guard let llmSlot = llmSlotID(for: account) else { return "" }
        let savedModel = settings.savedLanguageModels
            .first(where: { $0.id == llmSlot })?.model
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !savedModel.isEmpty, account.enabledModels.isEmpty || isModelEnabled(savedModel, on: account) {
            return savedModel
        }
        if let firstEnabled = enabledLanguageModels(for: account).first?.trimmingCharacters(in: .whitespacesAndNewlines),
           !firstEnabled.isEmpty {
            return firstEnabled
        }
        if let firstCustom = account.customModelIDs.first(where: {
            let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
            return !trimmed.isEmpty && (!account.supportsSpeech || ProviderModelDiscovery.isLikelyLanguageModel(trimmed))
        }) {
            return firstCustom.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let canonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
        return presets.first(where: { $0.id == canonical })?.defaultModel ?? ""
    }

    /// Resolves the model ID used when testing a speech provider account independently
    /// of whichever speech engine is currently active globally.
    public func resolvedTestSpeechModelID(for account: ProviderAccount, preferredModel: String? = nil) -> String {
        if let preferred = preferredModel?.trimmingCharacters(in: .whitespacesAndNewlines), !preferred.isEmpty {
            return preferred
        }
        guard let speechSlot = speechSlotID(for: account) else { return "" }
        let canonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
        let savedModel = settings.savedSpeechServices
            .first(where: { $0.id == speechSlot })?.model
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !savedModel.isEmpty,
           Self.isSpeechModelCandidate(savedModel, for: account, canonical: canonical),
           account.enabledModels.isEmpty || isModelEnabled(savedModel, on: account) {
            return savedModel
        }
        if let firstEnabled = enabledSpeechModels(for: account).first?.trimmingCharacters(in: .whitespacesAndNewlines),
           !firstEnabled.isEmpty {
            return firstEnabled
        }
        if let firstCustom = account.customModelIDs.first(where: {
            Self.isSpeechModelCandidate($0, for: account, canonical: canonical)
        }) {
            return firstCustom.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return speechPresets.first(where: { $0.id == canonical })?.defaultModel ?? ""
    }

    public struct ProviderConnectionTestOutcome: Sendable {
        public let isError: Bool
        public let message: String
        public let switchedLanguageModel: String?
        public let switchedSpeechModel: String?

        public init(
            isError: Bool,
            message: String,
            switchedLanguageModel: String? = nil,
            switchedSpeechModel: String? = nil
        ) {
            self.isError = isError
            self.message = message
            self.switchedLanguageModel = switchedLanguageModel
            self.switchedSpeechModel = switchedSpeechModel
        }
    }

    public static func evaluateDualConnectionTest(
        languageResult: Result<(result: TestResult, switchedModel: String?), Error>?,
        speechResult: Result<(result: TestResult, switchedModel: String?), Error>?
    ) -> ProviderConnectionTestOutcome {
        switch (languageResult, speechResult) {
        case let (.success(lang)?, .success(speech)?):
            if lang.switchedModel != nil || speech.switchedModel != nil {
                var parts: [String] = []
                if let lm = lang.switchedModel {
                    parts.append(L("Connected with %@ (%d ms).", lm, lang.result.latencyMillis))
                } else {
                    parts.append(L("Connected (%d ms)", lang.result.latencyMillis))
                }
                if let sm = speech.switchedModel {
                    parts.append(L("Connected with %@ (%d ms).", sm, speech.result.latencyMillis))
                } else {
                    parts.append(L("Connected (%d ms)", speech.result.latencyMillis))
                }
                return ProviderConnectionTestOutcome(
                    isError: false,
                    message: parts.joined(separator: " "),
                    switchedLanguageModel: lang.switchedModel,
                    switchedSpeechModel: speech.switchedModel
                )
            }
            return ProviderConnectionTestOutcome(
                isError: false,
                message: L("Connected (Language %d ms, Speech %d ms)", lang.result.latencyMillis, speech.result.latencyMillis),
                switchedLanguageModel: lang.switchedModel,
                switchedSpeechModel: speech.switchedModel
            )
        case let (.success(lang)?, .failure(speechErr)?):
            return ProviderConnectionTestOutcome(
                isError: true,
                message: L("Language OK (%d ms), Speech failed: %@", lang.result.latencyMillis, VoxtErrorDisplay.message(for: speechErr)),
                switchedLanguageModel: lang.switchedModel
            )
        case let (.failure(langErr)?, .success(speech)?):
            return ProviderConnectionTestOutcome(
                isError: true,
                message: L("Speech OK (%d ms), Language failed: %@", speech.result.latencyMillis, VoxtErrorDisplay.message(for: langErr)),
                switchedSpeechModel: speech.switchedModel
            )
        case let (.failure(langErr)?, .failure(speechErr)?):
            let combined = "\(VoxtErrorDisplay.message(for: langErr)); \(VoxtErrorDisplay.message(for: speechErr))"
            return ProviderConnectionTestOutcome(
                isError: true,
                message: L("Speech and Language both failed: %@", combined)
            )
        case let (.success(lang)?, nil):
            let msg = lang.switchedModel.map {
                L("Connected with %@ (%d ms).", $0, lang.result.latencyMillis)
            } ?? L("Connected (%d ms)", lang.result.latencyMillis)
            return ProviderConnectionTestOutcome(isError: false, message: msg, switchedLanguageModel: lang.switchedModel)
        case let (.failure(langErr)?, nil):
            return ProviderConnectionTestOutcome(isError: true, message: VoxtErrorDisplay.message(for: langErr))
        case let (nil, .success(speech)?):
            let msg = speech.switchedModel.map {
                L("Connected with %@ (%d ms).", $0, speech.result.latencyMillis)
            } ?? L("Connected (%d ms)", speech.result.latencyMillis)
            return ProviderConnectionTestOutcome(isError: false, message: msg, switchedSpeechModel: speech.switchedModel)
        case let (nil, .failure(speechErr)?):
            return ProviderConnectionTestOutcome(isError: true, message: VoxtErrorDisplay.message(for: speechErr))
        case (nil, nil):
            return ProviderConnectionTestOutcome(isError: false, message: "")
        }
    }

    public func addCustomModelID(_ modelID: String, to accountID: String) {
        let clean = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty,
              let account = configuredProviderAccounts.first(where: { $0.id == accountID }) else { return }
        var updated = account
        if !updated.customModelIDs.contains(clean) {
            updated.customModelIDs.append(clean)
        }
        if !updated.enabledModels.contains(clean) {
            if updated.enabledModels.isEmpty, updated.providerID != "custom" {
                updated.enabledModels = Array(Set(
                    Array(suggestedSpeechModels(for: account).prefix(4))
                        + Array(suggestedLanguageModels(for: account).prefix(4))
                )).sorted()
            }
            updated.enabledModels.append(clean)
        }
        if let llmSlot = llmSlotID(for: updated),
           let idx = settings.savedLanguageModels.firstIndex(where: { $0.id == llmSlot }) {
            let cur = settings.savedLanguageModels[idx].model.trimmingCharacters(in: .whitespacesAndNewlines)
            if cur.isEmpty || !updated.enabledModels.contains(cur) {
                settings.savedLanguageModels[idx].model = clean
                if settings.languageModel.preset == llmSlot {
                    settings.languageModel.model = clean
                }
            }
        }
        _ = saveProviderAccount(updated)
    }

    /// Updates a custom provider's primary saved model without switching the globally active provider.
    public func setCustomPrimaryModelID(_ modelID: String, for accountID: String, replacing previousModelID: String? = nil) {
        let clean = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty,
              let account = configuredProviderAccounts.first(where: { $0.id == accountID }) else { return }
        var updated = account
        let prev = previousModelID?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !prev.isEmpty, prev != clean, updated.customModelIDs.count == 1, updated.customModelIDs.first == prev {
            updated.customModelIDs = [clean]
            updated.enabledModels = [clean]
        } else {
            if !updated.customModelIDs.contains(clean) {
                updated.customModelIDs.append(clean)
            }
            if !updated.enabledModels.contains(clean) {
                updated.enabledModels.append(clean)
            }
        }
        if let llmSlot = llmSlotID(for: updated) {
            let canonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
            let isActive = settings.languageModel.preset == llmSlot
            settings.upsertSavedLanguageModel(
                SavedProviderProfile(
                    id: llmSlot,
                    preset: canonical,
                    label: updated.label,
                    endpoint: updated.llmBaseURL,
                    model: clean
                ),
                activate: isActive
            )
        }
        if !updated.supportsLanguage, let speechSlot = speechSlotID(for: updated) {
            let canonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
            let isActive = settings.speech.preset == speechSlot
            settings.upsertSavedSpeechService(
                SavedProviderProfile(
                    id: speechSlot,
                    preset: canonical,
                    label: updated.label,
                    endpoint: updated.effectiveSpeechEndpoint,
                    model: clean,
                    appID: updated.appID
                ),
                activate: isActive
            )
        }
        _ = saveProviderAccount(updated)
        pruneStaleModelRefs()
        saveNow()
        objectWillChange.send()
    }

    // MARK: - Standardized OAuth 2.1 + PKCE & /v1/models Auto-Discovery (Custom Providers)

    private static func customOAuthBundleAccount(for accountID: String) -> String {
        "oauth.custom.\(accountID)"
    }

    /// Returns locally cached live models immediately (even when stale or offline).
    public func cachedLiveModels(forPreset preset: String, baseURL: String?) -> [String] {
        let canonical = SavedProviderProfile.canonicalPreset(for: preset)
        let effectiveBase = (baseURL?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
            ?? presets.first(where: { $0.id == canonical })?.baseURL
            ?? ""
        guard !effectiveBase.isEmpty else { return [] }
        return ProviderModelDiscovery.cachedModels(for: effectiveBase, defaults: defaults) ?? []
    }

    public func isLiveModelsCacheFresh(forPreset preset: String, baseURL: String?) -> Bool {
        let canonical = SavedProviderProfile.canonicalPreset(for: preset)
        let effectiveBase = (baseURL?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
            ?? presets.first(where: { $0.id == canonical })?.baseURL
            ?? ""
        guard !effectiveBase.isEmpty else { return false }
        return ProviderModelDiscovery.isCacheFresh(for: effectiveBase, defaults: defaults)
    }

    /// Discovers OpenAI-compatible or Anthropic models via `GET /models` for any remote provider account.
    /// Serves persistent cache immediately when `!forceRefresh` and TTL is fresh; never wipes cached models on failure.
    @discardableResult
    public func discoverModelsForAccount(
        accountID: String,
        baseURLOverride: String? = nil,
        tokenOverride: String? = nil,
        forceRefresh: Bool = true,
        session: URLSession = .shared
    ) async throws -> [String] {
        guard let account = configuredProviderAccounts.first(where: { $0.id == accountID }) else {
            return []
        }
        let llmSlot = llmSlotID(for: account)
        let speechSlot = speechSlotID(for: account)
        let canonical = llmSlot.map(SavedProviderProfile.canonicalPreset(for:))
            ?? speechSlot.map(SavedProviderProfile.canonicalPreset(for:))
            ?? account.providerID
        let base = discoveryBaseURL(for: account, override: baseURLOverride)
        guard !base.isEmpty else { return [] }
        if !forceRefresh,
           ProviderModelDiscovery.isCacheFresh(for: base, defaults: defaults),
           let cached = ProviderModelDiscovery.cachedModels(for: base, defaults: defaults),
           !cached.isEmpty {
            return cached
        }
        let token = tokenOverride ?? {
            let existing = accountKey(for: account)
            return existing.isEmpty ? nil : existing
        }()
        let discovered: [String]
        do {
            discovered = try await ProviderModelDiscovery.fetchModels(
                baseURL: base,
                bearerToken: token,
                presetID: canonical,
                session: session
            )
        } catch {
            if !forceRefresh, let cached = ProviderModelDiscovery.cachedModels(for: base, defaults: defaults), !cached.isEmpty {
                return cached
            }
            throw error
        }
        guard !discovered.isEmpty else {
            return ProviderModelDiscovery.cachedModels(for: base, defaults: defaults) ?? []
        }
        ProviderModelDiscovery.saveCachedModels(discovered, for: base, defaults: defaults)
        modelDiscoveryRevision &+= 1

        var updated = configuredProviderAccounts.first(where: { $0.id == accountID }) ?? account
        let liveLangList: [String] = updated.supportsLanguage
            ? discovered.filter { !updated.supportsSpeech || ProviderModelDiscovery.isLikelyLanguageModel($0) }
            : []
        let liveLangSet = Set(liveLangList)
        let liveSpeechList: [String] = {
            guard updated.supportsSpeech, let speechSlot else { return [] }
            let speechCanonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
            return discovered.filter { ProviderModelDiscovery.isSupportedSpeechModel($0, forProvider: speechCanonical) }
        }()
        let liveSpeechSet = Set(liveSpeechList)
        let presetLangSet = Set(llmSlot.flatMap { slot in
            presets.first(where: { $0.id == SavedProviderProfile.canonicalPreset(for: slot) })?.models
        } ?? [])
        let presetSpeechSet = Set(speechSlot.flatMap { slot in
            speechPresets.first(where: { $0.id == SavedProviderProfile.canonicalPreset(for: slot) })?.models
        } ?? [])

        // Drop stale hardcoded presets absent from the live vendor response.
        let isStalePreset: (String) -> Bool = { id in
            (!liveLangSet.isEmpty && presetLangSet.contains(id) && !liveLangSet.contains(id) && !liveSpeechSet.contains(id))
                || (!liveSpeechSet.isEmpty && presetSpeechSet.contains(id) && !liveSpeechSet.contains(id) && !liveLangSet.contains(id))
        }
        updated.enabledModels.removeAll(where: isStalePreset)
        updated.customModelIDs.removeAll(where: isStalePreset)

        // Never bloat built-in providers' `enabledModels` with raw `/v1/models` dumps (e.g. Aliyun's 100 chat/omni models).
        let autoEnableAll = updated.providerID == "custom"
        for id in discovered {
            if !updated.customModelIDs.contains(id) && updated.customModelIDs.count < ProviderModelDiscovery.maxDiscoveredModels {
                updated.customModelIDs.append(id)
            }
            if autoEnableAll && !updated.enabledModels.contains(id) && updated.enabledModels.count < ProviderModelDiscovery.maxDiscoveredModels {
                updated.enabledModels.append(id)
            }
        }
        let existingSavedModel: String = {
            guard updated.supportsLanguage, let llmSlot else { return "" }
            return settings.savedLanguageModels.first(where: { $0.id == llmSlot })?.model
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        }()
        let existingSavedSpeechModel: String = {
            guard updated.supportsSpeech, let speechSlot else { return "" }
            return settings.savedSpeechServices.first(where: { $0.id == speechSlot })?.model
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        }()
        let builtInLLMDefault = llmSlot.flatMap { slot in
            presets.first(where: { $0.id == SavedProviderProfile.canonicalPreset(for: slot) })?.defaultModel
        }?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let builtInSpeechDefault = speechSlot.flatMap { slot in
            speechPresets.first(where: { $0.id == SavedProviderProfile.canonicalPreset(for: slot) })?.defaultModel
        }?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        _ = saveProviderAccount(updated)

        if updated.supportsLanguage,
           let llmSlot,
           !liveLangList.isEmpty,
           !existingSavedModel.isEmpty,
           presetLangSet.contains(existingSavedModel),
           !liveLangSet.contains(existingSavedModel),
           let replacement = ProviderModelDiscovery.pickDefaultLanguageModel(from: liveLangList) ?? liveLangList.first {
            let llmCanonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
            let isActive = settings.languageModel.preset == llmSlot
            settings.upsertSavedLanguageModel(
                SavedProviderProfile(
                    id: llmSlot,
                    preset: llmCanonical,
                    label: updated.label,
                    endpoint: updated.llmBaseURL,
                    model: replacement
                ),
                activate: isActive
            )
            saveNow()
            objectWillChange.send()
        } else if updated.supportsLanguage,
           existingSavedModel.isEmpty,
           builtInLLMDefault.isEmpty,
           let defaultModel = ProviderModelDiscovery.pickDefaultLanguageModel(from: discovered) {
            setCustomPrimaryModelID(defaultModel, for: accountID)
        }
        if updated.supportsSpeech,
           let speechSlot,
           !liveSpeechList.isEmpty,
           !existingSavedSpeechModel.isEmpty,
           presetSpeechSet.contains(existingSavedSpeechModel),
           !liveSpeechSet.contains(existingSavedSpeechModel),
           let replacement = ProviderModelDiscovery.pickDefaultSpeechModel(from: liveSpeechList, providerID: SavedProviderProfile.canonicalPreset(for: speechSlot)) ?? liveSpeechList.first {
            let speechCanonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
            let isActive = settings.speech.preset == speechSlot
            let effectiveEP = updated.effectiveSpeechEndpoint
            settings.upsertSavedSpeechService(
                SavedProviderProfile(
                    id: speechSlot,
                    preset: speechCanonical,
                    label: updated.label,
                    endpoint: effectiveEP,
                    model: replacement,
                    appID: updated.appID
                ),
                activate: isActive
            )
            saveNow()
            objectWillChange.send()
        } else if updated.supportsSpeech,
           existingSavedSpeechModel.isEmpty,
           builtInSpeechDefault.isEmpty,
           let speechSlot,
           let defaultSpeech = ProviderModelDiscovery.pickDefaultSpeechModel(from: discovered, allowAnyFallback: !updated.supportsLanguage) {
            let speechCanonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
            let isActive = settings.speech.preset == speechSlot
            let effectiveEP = updated.effectiveSpeechEndpoint
            settings.upsertSavedSpeechService(
                SavedProviderProfile(
                    id: speechSlot,
                    preset: speechCanonical,
                    label: updated.label,
                    endpoint: effectiveEP,
                    model: defaultSpeech,
                    appID: updated.appID
                ),
                activate: isActive
            )
            saveNow()
            objectWillChange.send()
        }
        pruneStaleModelRefs()
        return discovered
    }

    @discardableResult
    public func discoverModelsForCustomAccount(
        accountID: String,
        baseURLOverride: String? = nil,
        tokenOverride: String? = nil,
        forceRefresh: Bool = true,
        session: URLSession = .shared
    ) async throws -> [String] {
        try await discoverModelsForAccount(
            accountID: accountID,
            baseURLOverride: baseURLOverride,
            tokenOverride: tokenOverride,
            forceRefresh: forceRefresh,
            session: session
        )
    }

    /// Fetches live models directly from a provider's `/models` endpoint before an account is saved (e.g. Onboarding).
    /// Respects persistent cache when `!forceRefresh` and falls back to cached models on network error.
    public func fetchLiveModelsForPreset(
        preset: String,
        baseURL: String?,
        key: String?,
        forceRefresh: Bool = true,
        session: URLSession = .shared
    ) async throws -> [String] {
        let canonical = SavedProviderProfile.canonicalPreset(for: preset)
        let effectiveBase = (baseURL?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
            ?? presets.first(where: { $0.id == canonical })?.baseURL
            ?? ""
        guard !effectiveBase.isEmpty else { return [] }
        if !forceRefresh,
           ProviderModelDiscovery.isCacheFresh(for: effectiveBase, defaults: defaults),
           let cached = ProviderModelDiscovery.cachedModels(for: effectiveBase, defaults: defaults),
           !cached.isEmpty {
            return cached
        }
        do {
            let live = try await ProviderModelDiscovery.fetchModels(
                baseURL: effectiveBase,
                bearerToken: key,
                presetID: canonical,
                session: session
            )
            if !live.isEmpty {
                ProviderModelDiscovery.saveCachedModels(live, for: effectiveBase, defaults: defaults)
                return live
            }
            return ProviderModelDiscovery.cachedModels(for: effectiveBase, defaults: defaults) ?? []
        } catch {
            if !forceRefresh,
               let cached = ProviderModelDiscovery.cachedModels(for: effectiveBase, defaults: defaults),
               !cached.isEmpty {
                return cached
            }
            throw error
        }
    }

    /// Tests a language model connection.
    /// - When `allowAutoSwitch == false` (default for configured providers), fails loudly with the
    ///   exact failing model and a recommended replacement instead of silently rewriting settings.
    /// - When `allowAutoSwitch == true` (first-time onboarding where the UI explicitly announces the switch),
    ///   tries once with the recommended replacement and returns `switchedModel`.
    public func testLanguageProviderWithModelFallback(
        preset: String,
        baseURL: String?,
        model modelID: String?,
        key: String?,
        accountID: String? = nil,
        allowAutoSwitch: Bool = false,
        session: URLSession = .shared
    ) async throws -> (result: TestResult, switchedModel: String?) {
        let canonical = SavedProviderProfile.canonicalPreset(for: preset)
        let cleanBase = baseURL?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanModel = modelID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanKey = key?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveBase = (cleanBase?.isEmpty == false ? cleanBase : nil)
        let effectiveModel = (cleanModel?.isEmpty == false ? cleanModel : nil)
        let effectiveKey = (cleanKey?.isEmpty == false ? cleanKey : nil)
        let keySlot = accountID.flatMap { aid in
            configuredProviderAccounts.first(where: { $0.id == aid }).flatMap { llmSlotID(for: $0) }
        } ?? canonical

        do {
            let res = try await core.testProvider(
                CoreProvider(
                    preset: canonical,
                    baseURL: effectiveBase,
                    model: effectiveModel,
                    key: effectiveKey
                )
            )
            persistRotatedLanguageModelKey(res.rotatedKey, preset: keySlot)
            return (res, nil)
        } catch {
            persistRotatedLanguageModelKey((error as? CoreError)?.rotatedKey, preset: keySlot)
            guard ProviderModelDiscovery.isModelNotFoundError(error) else {
                throw error
            }
            let failedModel = effectiveModel
                ?? presets.first(where: { $0.id == canonical })?.defaultModel
                ?? ""
            let errorText = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            var candidate = ProviderModelDiscovery.extractSuggestedReplacementModel(from: errorText)
            if candidate == failedModel {
                candidate = nil
            }
            if candidate == nil {
                let discoveryBase = effectiveBase ?? presets.first(where: { $0.id == canonical })?.baseURL ?? ""
                if !discoveryBase.isEmpty {
                    let liveOrCached: [String]
                    if let live = try? await ProviderModelDiscovery.fetchModels(
                        baseURL: discoveryBase,
                        bearerToken: effectiveKey,
                        presetID: canonical,
                        session: session
                    ), !live.isEmpty {
                        ProviderModelDiscovery.saveCachedModels(live, for: discoveryBase, defaults: defaults)
                        liveOrCached = live
                    } else {
                        liveOrCached = ProviderModelDiscovery.cachedModels(for: discoveryBase, defaults: defaults) ?? []
                    }
                    let filtered = liveOrCached.filter { $0 != failedModel }
                    candidate = ProviderModelDiscovery.pickDefaultLanguageModel(from: filtered)
                }
            }
            if !allowAutoSwitch {
                let modelLabel = failedModel.isEmpty ? canonical : failedModel
                if let replacement = candidate, !replacement.isEmpty, replacement != failedModel {
                    throw CoreError(
                        code: CoreError.languageModel,
                        message: L("Model \"%@\" is unavailable or unsupported. Switch to \"%@\" in Language models.", modelLabel, replacement)
                    )
                }
                throw CoreError(
                    code: CoreError.languageModel,
                    message: L("Model \"%@\" is unavailable or unsupported. Choose another model in Language models.", modelLabel)
                )
            }
            guard let replacement = candidate, !replacement.isEmpty, replacement != failedModel else {
                throw error
            }
            do {
                let retryRes = try await core.testProvider(
                    CoreProvider(
                        preset: canonical,
                        baseURL: effectiveBase,
                        model: replacement,
                        key: effectiveKey
                    )
                )
                persistRotatedLanguageModelKey(retryRes.rotatedKey, preset: keySlot)
                if let accountID, configuredProviderAccounts.contains(where: { $0.id == accountID }) {
                    setCustomPrimaryModelID(replacement, for: accountID)
                } else {
                    if SavedProviderProfile.canonicalPreset(for: settings.languageModel.preset) == canonical {
                        settings.languageModel.model = replacement
                    }
                    if let idx = settings.savedLanguageModels.firstIndex(where: { SavedProviderProfile.canonicalPreset(for: $0.id) == canonical }) {
                        settings.savedLanguageModels[idx].model = replacement
                    }
                    saveNow()
                    objectWillChange.send()
                }
                return (retryRes, replacement)
            } catch {
                persistRotatedLanguageModelKey((error as? CoreError)?.rotatedKey, preset: keySlot)
                throw error
            }
        }
    }

    /// Tests a speech model connection.
    /// - When `allowAutoSwitch == false` (default for configured providers), fails loudly with the
    ///   exact failing model and a recommended replacement instead of silently rewriting settings.
    /// - When `allowAutoSwitch == true` (first-time onboarding where the UI explicitly announces the switch),
    ///   tries once with the recommended replacement and returns `switchedModel`.
    public func testSpeechProviderWithModelFallback(
        preset: String,
        endpoint: String?,
        model modelID: String?,
        key: String?,
        appID: String?,
        accountID: String? = nil,
        allowAutoSwitch: Bool = false,
        session: URLSession = .shared
    ) async throws -> (result: TestResult, switchedModel: String?) {
        let canonical = SavedProviderProfile.canonicalPreset(for: preset)
        let cleanEP = endpoint?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanModel = modelID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanKey = key?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanAppID = appID?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedAcct = accountID.flatMap { aid in configuredProviderAccounts.first(where: { $0.id == aid }) }
        let fallbackEP: String? = {
            guard canonical == "custom", let resolvedAcct else { return nil }
            let ep = resolvedAcct.effectiveSpeechEndpoint
            return ep.isEmpty ? nil : ep
        }()
        let effectiveEP = (cleanEP?.isEmpty == false ? cleanEP : fallbackEP)
        let effectiveModel = (cleanModel?.isEmpty == false ? cleanModel : nil)
        let effectiveKey = (cleanKey?.isEmpty == false ? cleanKey : nil)
        let effectiveAppID = (cleanAppID?.isEmpty == false ? cleanAppID : nil)

        do {
            let res = try await core.testSpeech(
                SpeechProvider(
                    preset: canonical,
                    endpoint: effectiveEP,
                    model: effectiveModel,
                    key: effectiveKey,
                    appID: effectiveAppID
                )
            )
            return (res, nil)
        } catch {
            guard ProviderModelDiscovery.isModelNotFoundError(error)
                    || ProviderModelDiscovery.isUnsupportedSpeechModelError(error) else {
                throw error
            }
            let speechPreset = speechPresets.first(where: { $0.id == canonical })
            let failedModel = effectiveModel ?? speechPreset?.defaultModel ?? ""
            let errorText = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            var candidate = ProviderModelDiscovery.extractSuggestedReplacementModel(from: errorText)
            if candidate == failedModel {
                candidate = nil
            }
            if let candidateVal = candidate, !ProviderModelDiscovery.isSupportedSpeechModel(candidateVal, forProvider: canonical) {
                candidate = nil
            }
            if candidate == nil,
               let presetDefault = speechPreset?.defaultModel?.trimmingCharacters(in: .whitespacesAndNewlines),
               !presetDefault.isEmpty,
               presetDefault != failedModel,
               ProviderModelDiscovery.isSupportedSpeechModel(presetDefault, forProvider: canonical) {
                candidate = presetDefault
            }
            let acct = accountID.flatMap { aid in configuredProviderAccounts.first(where: { $0.id == aid }) }
            if candidate == nil {
                let discoveryBase: String = {
                    if let acct {
                        let resolved = discoveryBaseURL(for: acct, override: effectiveEP)
                        if !resolved.isEmpty { return resolved }
                    }
                    let fallbacks = [
                        effectiveEP ?? "",
                        speechPreset?.restEndpoint ?? "",
                        speechPreset?.endpoint ?? "",
                        presets.first(where: { $0.id == canonical })?.baseURL ?? "",
                    ]
                    for raw in fallbacks {
                        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty, ProviderModelDiscovery.modelsEndpointURL(from: trimmed) != nil {
                            return trimmed
                        }
                    }
                    return ""
                }()
                if !discoveryBase.isEmpty {
                    let liveOrCached: [String]
                    if let live = try? await ProviderModelDiscovery.fetchModels(
                        baseURL: discoveryBase,
                        bearerToken: effectiveKey,
                        presetID: canonical,
                        session: session
                    ), !live.isEmpty {
                        ProviderModelDiscovery.saveCachedModels(live, for: discoveryBase, defaults: defaults)
                        liveOrCached = live
                    } else {
                        liveOrCached = ProviderModelDiscovery.cachedModels(for: discoveryBase, defaults: defaults) ?? []
                    }
                    let filtered = liveOrCached.filter { $0 != failedModel }
                    let isSpeechOnly = acct.map { !$0.supportsLanguage } ?? (presets.first(where: { $0.id == canonical }) == nil)
                    candidate = ProviderModelDiscovery.pickDefaultSpeechModel(from: filtered, providerID: canonical, allowAnyFallback: isSpeechOnly)
                }
            }
            if !allowAutoSwitch {
                let modelLabel = failedModel.isEmpty ? canonical : failedModel
                if let replacement = candidate, !replacement.isEmpty, replacement != failedModel {
                    throw CoreError(
                        code: CoreError.speech,
                        message: L("Model \"%@\" is unavailable or unsupported. Switch to \"%@\" in Speech models.", modelLabel, replacement)
                    )
                }
                throw CoreError(
                    code: CoreError.speech,
                    message: L("Model \"%@\" is unavailable or unsupported. Choose another model in Speech models.", modelLabel)
                )
            }
            guard let replacement = candidate, !replacement.isEmpty, replacement != failedModel else {
                throw error
            }
            let retryRes = try await core.testSpeech(
                SpeechProvider(
                    preset: canonical,
                    endpoint: effectiveEP,
                    model: replacement,
                    key: effectiveKey,
                    appID: effectiveAppID
                )
            )
            if let acct, let speechSlot = speechSlotID(for: acct) {
                var updated = acct
                if !updated.customModelIDs.contains(replacement) { updated.customModelIDs.append(replacement) }
                if !updated.enabledModels.contains(replacement) { updated.enabledModels.append(replacement) }
                let isActive = settings.speech.preset == speechSlot
                let ep = updated.effectiveSpeechEndpoint
                settings.upsertSavedSpeechService(
                    SavedProviderProfile(
                        id: speechSlot,
                        preset: canonical,
                        label: updated.label,
                        endpoint: ep,
                        model: replacement,
                        appID: updated.appID
                    ),
                    activate: isActive
                )
                _ = saveProviderAccount(updated)
            } else {
                if SavedProviderProfile.canonicalPreset(for: settings.speech.preset) == canonical {
                    settings.speech.model = replacement
                }
                if let idx = settings.savedSpeechServices.firstIndex(where: { SavedProviderProfile.canonicalPreset(for: $0.id) == canonical }) {
                    settings.savedSpeechServices[idx].model = replacement
                }
                saveNow()
                objectWillChange.send()
            }
            return (retryRes, replacement)
        }
    }

    /// Runs optional standardized RFC 9728 / 8414 / 7591 OAuth 2.1 + PKCE sign-in for any
    /// custom OpenAI-compatible provider, then best-effort auto-discovers its `/v1/models`.
    public func startCustomProviderOAuthSignIn(
        targetAccountID: String?,
        label: String,
        baseURL: String,
        speechEndpoint: String = "",
        supportsSpeech: Bool = false,
        supportsLanguage: Bool = true,
        session: URLSession = .shared
    ) async throws -> (account: ProviderAccount, discoveredModels: [String]) {
        guard !isScopeLocked(.providers) else {
            throw CoreError(code: CoreError.config, message: L("Disabled by your organization's policy."))
        }
        let cleanBase = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanBase.isEmpty else {
            throw CoreError(code: CoreError.config, message: L("Enter a provider base URL first."))
        }
        let existingClientID: String? = targetAccountID.flatMap { aid in
            guard let raw = keys.key(Self.customOAuthBundleAccount(for: aid)),
                  let data = raw.data(using: .utf8),
                  let bundle = try? JSONDecoder().decode(MCPOAuthTokenBundle.self, from: data) else {
                return nil
            }
            return bundle.clientID
        }
        let started = try await core.mcpOAuthStart(
            MCPOAuthStartRequest(endpoint: cleanBase, clientName: "Voxt iOS", clientID: existingClientID)
        )
        pendingCustomProviderOAuth = started
        guard let authURL = URL(string: started.authorizeURL) else {
            pendingCustomProviderOAuth = nil
            throw CoreError(code: CoreError.config, message: L("Invalid authorization URL."))
        }
        let presented = OAuthBrowserPresenter.shared.present(url: authURL) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let sid = self.pendingCustomProviderOAuth?.sessionID else { return }
                try? await self.core.mcpOAuthCancel(MCPOAuthCancelRequest(sessionID: sid))
            }
        }
        guard presented else {
            throw CoreError(code: CoreError.cancelled, message: L("Browser unavailable. Paste the callback link instead."))
        }
        defer {
            OAuthBrowserPresenter.shared.dismiss(notify: false)
        }
        let tokens = try await core.mcpOAuthWait(MCPOAuthWaitRequest(sessionID: started.sessionID))
        pendingCustomProviderOAuth = nil
        return try await finalizeCustomProviderOAuth(
            tokens: tokens,
            targetAccountID: targetAccountID,
            label: label,
            baseURL: cleanBase,
            speechEndpoint: speechEndpoint,
            supportsSpeech: supportsSpeech,
            supportsLanguage: supportsLanguage,
            session: session
        )
    }

    /// Manual callback paste fallback for standardized custom-provider OAuth 2.1 + PKCE sign-in.
    public func completeCustomProviderOAuthManual(
        input: String,
        targetAccountID: String?,
        label: String,
        baseURL: String,
        speechEndpoint: String = "",
        supportsSpeech: Bool = false,
        supportsLanguage: Bool = true,
        session: URLSession = .shared
    ) async throws -> (account: ProviderAccount, discoveredModels: [String]) {
        guard !isScopeLocked(.providers) else {
            throw CoreError(code: CoreError.config, message: L("Disabled by your organization's policy."))
        }
        let cleanBase = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanBase.isEmpty else {
            throw CoreError(code: CoreError.config, message: L("Enter a provider base URL first."))
        }
        var req = MCPOAuthExchangeRequest(input: input)
        if let pending = pendingCustomProviderOAuth {
            req.sessionID = pending.sessionID
            req.tokenEndpoint = pending.tokenEndpoint
            req.clientID = pending.clientID
            req.clientSecret = pending.clientSecret
            req.redirectURI = pending.redirectURI
            req.state = pending.state
            req.verifier = pending.verifier
            req.resource = pending.resource
        }
        let tokens = try await core.mcpOAuthExchange(req)
        pendingCustomProviderOAuth = nil
        OAuthBrowserPresenter.shared.dismiss(notify: false)
        return try await finalizeCustomProviderOAuth(
            tokens: tokens,
            targetAccountID: targetAccountID,
            label: label,
            baseURL: cleanBase,
            speechEndpoint: speechEndpoint,
            supportsSpeech: supportsSpeech,
            supportsLanguage: supportsLanguage,
            session: session
        )
    }

    private func finalizeCustomProviderOAuth(
        tokens: MCPOAuthTokenBundle,
        targetAccountID: String?,
        label: String,
        baseURL: String,
        speechEndpoint: String,
        supportsSpeech: Bool,
        supportsLanguage: Bool,
        session: URLSession
    ) async throws -> (account: ProviderAccount, discoveredModels: [String]) {
        let token = tokens.accessToken.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !token.isEmpty else {
            throw CoreError(code: CoreError.config, message: L("OAuth sign-in did not return an access token."))
        }
        let account: ProviderAccount
        if let targetID = targetAccountID,
           var existing = configuredProviderAccounts.first(where: { $0.id == targetID }) {
            let trimmedLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedLabel.isEmpty { existing.label = trimmedLabel }
            existing.llmBaseURL = baseURL
            existing.speechEndpoint = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
            existing.supportsSpeech = supportsSpeech
            existing.supportsLanguage = supportsLanguage || !supportsSpeech
            _ = saveProviderAccount(existing, apiKey: token)
            account = existing
        } else {
            let (created, err) = createCustomOpenAICompatibleAccount(
                label: label,
                llmBaseURL: baseURL,
                speechEndpoint: speechEndpoint,
                apiKey: token,
                supportsSpeech: supportsSpeech,
                supportsLanguage: supportsLanguage
            )
            if let err {
                throw CoreError(code: CoreError.config, message: L("Couldn't save key (%d).", Int(err)))
            }
            account = created
        }
        if let encoded = try? JSONEncoder().encode(tokens),
           let raw = String(data: encoded, encoding: .utf8) {
            _ = saveKey(raw, for: Self.customOAuthBundleAccount(for: account.id))
        }
        let discovered = (try? await discoverModelsForCustomAccount(
            accountID: account.id,
            baseURLOverride: baseURL,
            tokenOverride: token,
            session: session
        )) ?? []
        let refreshed = configuredProviderAccounts.first(where: { $0.id == account.id }) ?? account
        return (refreshed, discovered)
    }

    public func togglePinSpeechModel(_ refKey: String) {
        if let idx = settings.pinnedSpeechModels.firstIndex(of: refKey) {
            settings.pinnedSpeechModels.remove(at: idx)
        } else {
            settings.pinnedSpeechModels.insert(refKey, at: 0)
        }
        saveNow()
        objectWillChange.send()
    }

    public func togglePinLanguageModel(_ refKey: String) {
        if let idx = settings.pinnedLanguageModels.firstIndex(of: refKey) {
            settings.pinnedLanguageModels.remove(at: idx)
        } else {
            settings.pinnedLanguageModels.insert(refKey, at: 0)
        }
        saveNow()
        objectWillChange.send()
    }

    /// Canonical recent language-model refs: only keeps models whose provider account still exists
    /// AND is still enabled on that account, filtering BEFORE truncating to `limit`.
    public func validRecentLanguageModelRefs(limit: Int = 4) -> [String] {
        var out: [String] = []
        let accountsByID = Dictionary(uniqueKeysWithValues: configuredLanguageAccounts.map { ($0.id, $0) })
        for ref in settings.recentLanguageModels {
            guard !out.contains(ref),
                  let parsed = Self.parseModelRefKey(ref),
                  let account = accountsByID[parsed.accountID],
                  enabledLanguageModels(for: account).contains(parsed.modelID) else {
                continue
            }
            out.append(ref)
            if out.count >= limit { break }
        }
        return out
    }

    /// Canonical recent speech-model refs: normalizes legacy keys (`local::localANE` / `local::local`),
    /// keeps only installed local models and existing enabled remote models, filtering BEFORE truncating to `limit`.
    public func validRecentSpeechModelRefs(limit: Int = 4) -> [String] {
        var out: [String] = []
        let accountsByID = Dictionary(uniqueKeysWithValues: configuredSpeechAccounts.map { ($0.id, $0) })
        for raw in settings.recentSpeechModels {
            let normalized: String
            switch raw {
            case "local::localANE":
                normalized = "local::qwen3_17B"
            case "local::local":
                normalized = settings.speech.localRecognition == .qwen3_17B ? "local::qwen3_17B" : "local::qwen3_06B"
            default:
                normalized = raw
            }
            guard !out.contains(normalized) else { continue }
            let valid: Bool
            switch normalized {
            case "local::onDevice":
                valid = true
            case "local::qwen3_17B":
                valid = isLocal17BInstalled
            case "local::qwen3_06B":
                valid = isLocal06BInstalled
            default:
                if let parsed = Self.parseModelRefKey(normalized),
                   let account = accountsByID[parsed.accountID] {
                    valid = enabledSpeechModels(for: account).contains(parsed.modelID)
                } else {
                    valid = false
                }
            }
            guard valid else { continue }
            out.append(normalized)
            if out.count >= limit { break }
        }
        return out
    }

    /// Removes refs pointing to deleted provider accounts, disabled models, or uninstalled local models
    /// from both `recent*` and `pinned*` lists so picker shortcuts stay strictly consistent.
    public func pruneStaleModelRefs() {
        let langAccounts = Dictionary(uniqueKeysWithValues: configuredLanguageAccounts.map { ($0.id, $0) })
        let speechAccounts = Dictionary(uniqueKeysWithValues: configuredSpeechAccounts.map { ($0.id, $0) })

        func isValidLangRef(_ ref: String) -> Bool {
            guard let parsed = Self.parseModelRefKey(ref),
                  let account = langAccounts[parsed.accountID] else { return false }
            return enabledLanguageModels(for: account).contains(parsed.modelID)
        }

        func isValidSpeechRef(_ raw: String) -> Bool {
            switch raw {
            case "local::onDevice":
                return true
            case "local::localANE", "local::qwen3_17B":
                return isLocal17BInstalled
            case "local::qwen3_06B":
                return isLocal06BInstalled
            case "local::local":
                return settings.speech.localRecognition == .qwen3_17B ? isLocal17BInstalled : isLocal06BInstalled
            default:
                guard let parsed = Self.parseModelRefKey(raw),
                      let account = speechAccounts[parsed.accountID] else { return false }
                return enabledSpeechModels(for: account).contains(parsed.modelID)
            }
        }

        settings.recentLanguageModels.removeAll { !isValidLangRef($0) }
        settings.pinnedLanguageModels.removeAll { !isValidLangRef($0) }
        settings.recentSpeechModels.removeAll { !isValidSpeechRef($0) }
        settings.pinnedSpeechModels.removeAll { !isValidSpeechRef($0) }
    }

    public func recordRecentSpeechModel(_ refKey: String) {
        settings.recentSpeechModels.removeAll { $0 == refKey }
        settings.recentSpeechModels.insert(refKey, at: 0)
        if settings.recentSpeechModels.count > 5 {
            settings.recentSpeechModels = Array(settings.recentSpeechModels.prefix(5))
        }
    }

    public func recordRecentLanguageModel(_ refKey: String) {
        settings.recentLanguageModels.removeAll { $0 == refKey }
        settings.recentLanguageModels.insert(refKey, at: 0)
        if settings.recentLanguageModels.count > 5 {
            settings.recentLanguageModels = Array(settings.recentLanguageModels.prefix(5))
        }
    }

    public func activateSpeechModel(account: ProviderAccount, model modelID: String) {
        guard !isScopeLocked(.speechModel) else { return }
        guard let speechSlot = speechSlotID(for: account) else { return }
        let canonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
        let effectiveEP = account.effectiveSpeechEndpoint
        let profile = SavedProviderProfile(
            id: speechSlot,
            preset: canonical,
            label: account.label,
            endpoint: effectiveEP,
            model: modelID,
            appID: account.appID
        )
        settings.speech.engine = .remote
        settings.upsertSavedSpeechService(profile, activate: true)
        if pendingModelReselection == .speech {
            pendingModelReselection = nil
        }
        recordRecentSpeechModel(Self.modelRefKey(accountID: account.id, modelID: modelID))
        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
    }

    public func activateLanguageModel(account: ProviderAccount, model modelID: String) {
        guard !isScopeLocked(.languageModel) else { return }
        guard let llmSlot = llmSlotID(for: account) else { return }
        let canonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
        let profile = SavedProviderProfile(
            id: llmSlot,
            preset: canonical,
            label: account.label,
            endpoint: account.llmBaseURL,
            model: modelID
        )
        settings.transcribe.cleanup = true
        settings.speech.localCleanup = false
        settings.speech.useCloudCleanupWithLocalASR = true
        settings.upsertSavedLanguageModel(profile, activate: true)
        if pendingModelReselection == .language {
            pendingModelReselection = nil
        }
        recordRecentLanguageModel(Self.modelRefKey(accountID: account.id, modelID: modelID))
        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
    }

    /// It can be chosen: one that an update left uncompiled compiles once chosen.
    public var isQwenANEReady: Bool {
        switch aneModelManager.phase {
        case .ready, .downloaded, .compiling: true
        default: false
        }
    }

    public func activateLocalSpeech(_ engine: SpeechEngineKind) {
        guard !isScopeLocked(.speechModel) else { return }
        let key: String
        switch engine {
        case .onDevice:
            settings.speech.engine = .onDevice
            settings.speech.localModel = .appleSpeech
            if pendingModelReselection == .speech { pendingModelReselection = nil }
            key = "local::onDevice"
        case .localANE:
            // Normalize legacy `.localANE` to canonical `.onDevice` + `.qwen3ASR17BANE` so cold reloads never revert.
            settings.speech.engine = .onDevice
            settings.speech.localModel = .qwen3ASR17BANE
            settings.speech.localRecognition = .qwen3_17B
            if pendingModelReselection == .speech { pendingModelReselection = nil }
            key = "local::qwen3_17B"
        case .local:
            settings.speech.engine = .local
            settings.speech.localModel = .appleSpeech
            if pendingModelReselection == .speech { pendingModelReselection = nil }
            key = settings.speech.localRecognition == .qwen3_17B ? "local::qwen3_17B" : "local::qwen3_06B"
        case .remote:
            guard isActiveSpeechModelConfigured else {
                pendingModelReselection = .speech
                return
            }
            settings.speech.engine = .remote
            if pendingModelReselection == .speech { pendingModelReselection = nil }
            key = "local::remote"
        }
        recordRecentSpeechModel(key)
        saveNow()
        syncExperimentalKeyboardMicConfig()
        objectWillChange.send()
    }

    public func useProviderForSpeech(_ entry: AIProviderEntry) {
        if let account = configuredSpeechAccounts.first(where: { $0.providerID == entry.id }) {
            let defaultModel = enabledSpeechModels(for: account).first ?? ""
            activateSpeechModel(account: account, model: defaultModel)
        } else if let speechID = entry.speechPresetID {
            settings.speech.engine = .remote
            selectSpeechPreset(speechID)
            syncExperimentalKeyboardMicConfig()
        }
    }

    public func useProviderForLanguage(_ entry: AIProviderEntry) {
        if let account = configuredLanguageAccounts.first(where: { $0.providerID == entry.id }) {
            let defaultModel = enabledLanguageModels(for: account).first ?? ""
            activateLanguageModel(account: account, model: defaultModel)
        } else if let llmID = entry.llmPresetID {
            selectLanguageModelPreset(llmID)
            syncExperimentalKeyboardMicConfig()
        }
    }

    // MARK: - Secondary Role Overrides (Provider-First: pick ONLY from configured ProviderAccounts)

    /// Sets or clears the optional speech model override for long / Main App sessions (`speech.long`).
    public func setSpeechLongOverride(_ selection: SpeechModelSelection?) {
        guard let selection else {
            settings.speechLongOverride = nil
            saveNow()
            objectWillChange.send()
            return
        }
        switch selection {
        case .local(let engine):
            settings.speechLongOverride = AppSettings.SpeechRoleOverride(
                engine: engine == .localANE ? .onDevice : engine,
                localModel: engine == .localANE ? .qwen3ASR17BANE : .appleSpeech,
                accountID: "",
                slotID: "",
                model: ""
            )
        case .remote(let accountID, let modelID):
            guard let account = configuredSpeechAccounts.first(where: { $0.id == accountID }),
                  let slotID = speechSlotID(for: account) else { return }
            settings.speechLongOverride = AppSettings.SpeechRoleOverride(
                engine: .remote,
                localModel: .appleSpeech,
                accountID: account.id,
                slotID: slotID,
                model: modelID
            )
        }
        saveNow()
        objectWillChange.send()
    }

    /// Sets or clears the optional language model override for meeting summaries & follow-up Q&A (`llm.reasoning`).
    public func setSummaryLLMOverride(_ selection: LanguageModelSelection?) {
        guard let selection else {
            settings.summaryLLMOverride = nil
            saveNow()
            objectWillChange.send()
            return
        }
        switch selection {
        case .off:
            settings.summaryLLMOverride = nil
        case .remote(let accountID, let modelID):
            guard let account = configuredLanguageAccounts.first(where: { $0.id == accountID }),
                  let slotID = llmSlotID(for: account) else { return }
            settings.summaryLLMOverride = AppSettings.LanguageRoleOverride(
                accountID: account.id,
                slotID: slotID,
                model: modelID
            )
        }
        saveNow()
        objectWillChange.send()
    }

    /// Human-readable label for the secondary long-recording speech override (`nil` = same as default).
    public var speechLongOverrideLabel: String {
        guard let override = settings.speechLongOverride else {
            return L("Same as default")
        }
        if override.engine == .local { return settings.speech.localRecognition.name }
        if override.engine != .remote {
            let local = override.engine == .localANE ? LocalSpeechModelID.qwen3ASR17BANE : override.localModel
            return local == .qwen3ASR17BANE ? L("Qwen3-ASR 1.7B") : L("Apple Speech")
        }
        guard let account = configuredSpeechAccounts.first(where: { $0.id == override.accountID }) else {
            return L("Same as default")
        }
        let m = override.model.trimmingCharacters(in: .whitespacesAndNewlines)
        return m.isEmpty ? accountDisplayName(account) : m
    }

    /// Human-readable label for the secondary meeting-summary LLM override (`nil` = same as default).
    public var summaryLLMOverrideLabel: String {
        guard let override = settings.summaryLLMOverride,
              let account = configuredLanguageAccounts.first(where: { $0.id == override.accountID }) else {
            return L("Same as default")
        }
        let m = override.model.trimmingCharacters(in: .whitespacesAndNewlines)
        return m.isEmpty ? accountDisplayName(account) : m
    }
}
