import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Settings: concise ASR -> LLM -> Keyboard hierarchy with collapsible personalisation,
/// native search, and a desktop sync extension slot.
struct SettingsView: View {
    @ObservedObject var model: AppModel
    @State private var search = ""
    @State private var showDictionary = false
    @State private var copiedVersion = false
    @State private var versionTapCount = 0
    @State private var lastVersionTap = Date.distantPast
    @State private var developerUnlockedNotice = false
    @Environment(\.voxtTheme) private var theme

    private var query: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func matches(_ terms: String...) -> Bool {
        guard !query.isEmpty else { return true }
        return terms.contains { $0.localizedCaseInsensitiveContains(query) }
    }

    private var showPipelineSection: Bool {
        matches(L("Speech models"), L("Turns your voice into text"), model.speechDisplayName, "asr", "whisper")
            || matches(L("Language models"), L("Cleans up, translates, and rewrites text"), llmRowValue, "llm", "api", "key")
            || matches(L("Voxt keyboard"), L("Speak in any app"), L("Keyboard"))
    }

    private var showFeaturesSection: Bool {
        matches(L("Transcribe"), transcribeSummary)
            || matches(L("Translate"), model.languageName(model.settings.translate.targetLanguage))
            || matches(L("Rewrite"), L("Clean up speech"), L("Raw"))
    }

    private var showLanguagesSection: Bool {
        matches(L("Languages"), L("App language"), L("Main language"), L("Other languages I speak"))
    }

    private var showDictionarySection: Bool {
        matches(L("Dictionary"), L("Snippets"), L("Terms"), L("Notes"))
    }

    private var showDeveloperSection: Bool {
        model.settings.developer.enabled
            && matches(L("Developer options"), "developer", "debug", "prompt", "streaming", "headstart")
    }

    private var hasAnyMatch: Bool {
        showPipelineSection || showFeaturesSection || showLanguagesSection || showDictionarySection || showDeveloperSection
    }

    var body: some View {
        Form {
            if !hasAnyMatch {
                Section {
                    VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching settings."))
                        .listRowBackground(Color.clear)
                }
            }

            if showPipelineSection {
                Section {
                    if matches(L("Speech models"), L("Turns your voice into text"), model.speechDisplayName, "asr", "whisper") {
                        NavigationLink {
                            SpeechSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Speech models"),
                                subtitle: L("Turns your voice into text"),
                                value: model.speechDisplayName,
                                statusActive: true
                            )
                        }
                        .accessibilityIdentifier("settings.speechModels")
                    }

                    if matches(L("Language models"), L("Cleans up, translates, and rewrites text"), llmRowValue, "llm", "api", "key") {
                        NavigationLink {
                            LanguageModelSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Language models"),
                                subtitle: L("Cleans up, translates, and rewrites text"),
                                value: llmRowValue,
                                statusActive: model.llmReady
                            )
                        }
                        .accessibilityIdentifier("settings.languageModels")
                    }

                    if matches(L("Voxt keyboard"), L("Speak in any app"), L("Keyboard")) {
                        NavigationLink {
                            KeyboardSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Voxt keyboard"),
                                subtitle: L("Speak in any app"),
                                value: model.keyboardActive ? L("Ready") : L("Guide"),
                                statusActive: model.keyboardActive ? true : nil
                            )
                        }
                        .accessibilityIdentifier("settings.keyboard")
                    }
                } header: {
                    VoxtSectionHeader(L("Models"))
                        .textCase(nil)
                }
            }

            if showFeaturesSection {
                Section {
                    if matches(L("Transcribe"), transcribeSummary) {
                        NavigationLink {
                            FeatureSettingsView(title: L("Transcribe"), feature: $model.settings.transcribe, structure: true)
                        } label: {
                            VoxtSettingRow(
                                title: L("Transcribe"),
                                value: transcribeSummary
                            )
                        }
                    }

                    if matches(L("Translate"), model.languageName(model.settings.translate.targetLanguage)) {
                        NavigationLink {
                            TranslateSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Translate"),
                                value: model.languageName(model.settings.translate.targetLanguage)
                            )
                        }
                    }

                    if matches(L("Rewrite"), L("Clean up speech"), L("Raw")) {
                        NavigationLink {
                            FeatureSettingsView(title: L("Rewrite"), feature: $model.settings.rewrite, structure: false)
                        } label: {
                            VoxtSettingRow(
                                title: L("Rewrite"),
                                value: model.settings.rewrite.cleanup ? L("Clean up speech") : L("Raw")
                            )
                        }
                    }
                } header: {
                    VoxtSectionHeader(L("Features"))
                        .textCase(nil)
                }
            }

            if showLanguagesSection || showDictionarySection {
                Section {
                    if showLanguagesSection {
                        Picker(L("App language"), selection: $model.settings.general.language) {
                            Text(L("Same as this iPhone")).tag("")
                            ForEach(AppLocalization.supported, id: \.self) { tag in
                                Text(AppLocalization.displayName(tag)).tag(tag)
                            }
                        }
                        .accessibilityIdentifier("settings.appLanguage")

                        LanguagePicker(
                            model: model,
                            title: L("Main language"),
                            code: $model.settings.general.mainLanguage,
                            automatic: true
                        )

                        NavigationLink {
                            OtherLanguages(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Other languages I speak"),
                                value: model.settings.general.otherLanguages.isEmpty
                                    ? nil
                                    : "\(model.settings.general.otherLanguages.count)"
                            )
                        }
                    }

                    if showDictionarySection {
                        DisclosureGroup(isExpanded: Binding(
                            get: { !query.isEmpty || showDictionary },
                            set: { showDictionary = $0 }
                        )) {
                            NavigationLink {
                                DictionarySettings(model: model)
                            } label: {
                                VoxtSettingRow(
                                    title: L("Dictionary"),
                                    value: dictionarySummary
                                )
                            }

                            NavigationLink {
                                SnippetSettings(model: model)
                            } label: {
                                VoxtSettingRow(
                                    title: L("Snippets"),
                                    value: model.settings.snippets.isEmpty ? nil : "\(model.settings.snippets.count)"
                                )
                            }
                        } label: {
                            VoxtSettingRow(
                                title: L("Dictionary"),
                                value: dictionarySummary
                            )
                        }
                    }
                } header: {
                    VoxtSectionHeader(L("Languages & dictionary"))
                        .textCase(nil)
                }
            }

            if let syncProvider = model.syncProvider, query.isEmpty {
                Section {
                    HStack {
                        VoxtSettingRow(
                            title: L("Desktop sync"),
                            subtitle: syncProvider.displayName,
                            statusActive: model.syncStatus != .localOnly
                        )
                        Button(model.syncStatus == .syncing ? L("Syncing…") : L("Sync now")) {
                            Task { await model.syncWithDesktop() }
                        }
                        .buttonStyle(.voxt(.secondary, size: .compact))
                        .disabled(model.syncStatus == .syncing)
                    }
                }
            }

            if showDeveloperSection {
                Section {
                    NavigationLink {
                        DeveloperSettings(model: model)
                    } label: {
                        VoxtSettingRow(
                            title: L("Developer options"),
                            subtitle: L("Latency tuning and prompt overrides")
                        )
                    }
                    .accessibilityIdentifier("settings.developer")
                }
            }

            if query.isEmpty {
                Section {
                    Text(L("With \"Only on this iPhone\" on, your speech stays on this device; turning it off lets Apple's servers help recognise it, and a remote speech model sends audio to that service. Text goes only to the language model you set up; API keys stay in this iPhone's Keychain."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.vertical, 2)
                }

                Section {
                    Button {
                        handleVersionTap()
                    } label: {
                        VoxtSettingRow(
                            title: L("Version"),
                            value: developerUnlockedNotice
                                ? L("Developer options unlocked")
                                : (copiedVersion ? L("Copied") : AppBuildInfo.currentDisplay)
                        )
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("settings.version")
                }

                #if DEBUG
                Section {
                    NavigationLink {
                        VoxtDesignCatalogView()
                    } label: {
                        VoxtSettingRow(
                            title: "VoxtDesign",
                            value: "Catalog"
                        )
                    }
                }
                #endif
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: L("Search settings"))
        .navigationTitle(L("Settings"))
    }

    private var llmRowValue: String {
        let modelID = model.settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
        if !modelID.isEmpty {
            return "\(model.llmDisplayName) · \(modelID)"
        }
        return model.llmDisplayName
    }

    private var transcribeSummary: String {
        if !model.settings.transcribe.cleanup { return L("Raw") }
        return model.settings.transcribe.structure ? L("Lists and paragraphs") : L("Clean up speech")
    }

    private var dictionarySummary: String {
        if !model.settings.dictionary.enabled { return L("Off") }
        let count = model.settings.dictionary.terms.count
        return count == 0 ? L("On") : "\(count)"
    }

    private func handleVersionTap() {
        let now = Date()
        if now.timeIntervalSince(lastVersionTap) > 3 {
            versionTapCount = 0
        }
        lastVersionTap = now
        versionTapCount += 1

        if !model.settings.developer.enabled && versionTapCount >= 5 {
            versionTapCount = 0
            model.settings.developer.enabled = true
            VoxtHaptics.success()
            developerUnlockedNotice = true
            Task {
                try? await Task.sleep(for: .seconds(2))
                developerUnlockedNotice = false
            }
            return
        }

        Clipboard.copy("Voxt \(AppBuildInfo.currentDisplay)")
        VoxtHaptics.lightImpact()
        copiedVersion = true
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            copiedVersion = false
        }
    }
}

struct DeveloperSettings: View {
    @ObservedObject var model: AppModel
    @State private var resetDone = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                Toggle(L("Live streaming recognition"), isOn: $model.settings.developer.liveStreamingEnabled)
                Toggle(L("Speculative pre-cleanup"), isOn: $model.settings.developer.speculativeHeadStartEnabled)
            } header: {
                VoxtSectionHeader(L("Latency & pipeline"))
                    .textCase(nil)
            } footer: {
                Text(L("Streams audio while you speak and pre-runs cleanup on pauses so results appear almost immediately after you stop."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                NavigationLink {
                    FeatureSettingsView(title: L("Transcribe"), feature: $model.settings.transcribe, structure: true)
                } label: {
                    VoxtSettingRow(
                        title: L("Transcribe"),
                        value: model.settings.transcribe.prompt.isEmpty ? L("Default") : L("Custom")
                    )
                }

                NavigationLink {
                    TranslateSettings(model: model)
                } label: {
                    VoxtSettingRow(
                        title: L("Translate"),
                        value: model.settings.translate.prompt.isEmpty ? L("Default") : L("Custom")
                    )
                }

                NavigationLink {
                    FeatureSettingsView(title: L("Rewrite"), feature: $model.settings.rewrite, structure: false)
                } label: {
                    VoxtSettingRow(
                        title: L("Rewrite"),
                        value: model.settings.rewrite.prompt.isEmpty ? L("Default") : L("Custom")
                    )
                }
            } header: {
                VoxtSectionHeader(L("Prompt rules"))
                    .textCase(nil)
            }

            Section {
                Button {
                    model.settings.resetDeveloperDefaults()
                    VoxtHaptics.success()
                    resetDone = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        resetDone = false
                    }
                } label: {
                    VoxtSettingRow(
                        title: resetDone ? L("Defaults restored") : L("Reset developer options to defaults")
                    )
                }
                .accessibilityIdentifier("developer.reset")

                Button(role: .destructive) {
                    model.settings.developer.enabled = false
                    dismiss()
                } label: {
                    Text(L("Hide developer options"))
                }
                .accessibilityIdentifier("developer.hide")
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Developer options"))
    }
}

struct LanguageModelSettings: View {
    @ObservedObject var model: AppModel
    @State private var testing = false
    @State private var testResult: String?
    @State private var testSucceeded = false
    @State private var testTask: Task<Void, Never>?
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        let lm = $model.settings.languageModel
        let preset = model.preset
        Form {
            Section {
                Picker(L("Service"), selection: lm.preset) {
                    ForEach(model.presets) { Text($0.name).tag($0.id) }
                }
                .accessibilityIdentifier("lm.service")

                VoxtLabeledField(
                    label: L("API address"),
                    placeholder: preset?.baseURL ?? L("API address, https://…/v1"),
                    text: lm.baseURL,
                    identifier: "lm.baseURL"
                )

                VoxtLabeledField(
                    label: L("Model"),
                    placeholder: preset?.defaultModel ?? L("Model"),
                    text: lm.model,
                    identifier: "lm.model"
                )

                if let models = preset?.models, !models.isEmpty {
                    Picker(L("Suggested models"), selection: lm.model) {
                        Text(L("Default")).tag("")
                        ForEach(models, id: \.self) { Text($0).tag($0) }
                    }
                }
            } footer: {
                Text(L("Leave the address and the model empty to use the service's defaults."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                KeyField(
                    model: model,
                    title: preset?.keyOptional == true ? L("API key (optional)") : L("API key"),
                    account: KeyAccount.languageModel(model.settings.languageModel.preset),
                    identifier: "lm.key"
                )
                if let url = preset?.keyURL.flatMap(URL.init(string:)) {
                    Link(destination: url) {
                        HStack {
                            Text(L("Get an API key"))
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }
            }

            Section {
                Button {
                    testTask?.cancel()
                    testTask = Task { await test() }
                } label: {
                    HStack(spacing: VoxtSpacing.sp2) {
                        if testing {
                            ProgressView().controlSize(.small)
                        }
                        Text(testing ? L("Testing…") : L("Test connection"))
                    }
                }
                .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                .disabled(testing)
                .accessibilityIdentifier("lm.test")
                .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                .listRowBackground(Color.clear)

                if let testResult {
                    VoxtNotice(
                        tone: testSucceeded ? .neutral : .error,
                        message: testResult,
                        messageIdentifier: "lm.result"
                    )
                    .listRowInsets(EdgeInsets(top: 4, leading: 0, bottom: 4, trailing: 0))
                    .listRowBackground(Color.clear)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Language models"))
        .onChange(of: model.settings.languageModel.preset) { _, _ in
            testTask?.cancel()
            testTask = nil
            testing = false
            model.settings.languageModel.baseURL = ""
            model.settings.languageModel.model = ""
            testResult = nil
            testSucceeded = false
        }
        .onDisappear {
            testTask?.cancel()
            testTask = nil
            testing = false
        }
    }

    private func test() async {
        testing = true
        defer {
            if !Task.isCancelled {
                testing = false
            }
        }
        do {
            let result = try await model.core.testProvider(model.settings.languageModel.provider(keys: model.keys))
            guard !Task.isCancelled else { return }
            testSucceeded = true
            testResult = L("Connected in %d ms.", result.latencyMillis)
        } catch {
            guard !Task.isCancelled else { return }
            testSucceeded = false
            testResult = L("Not connected: %@", error.localizedDescription)
        }
    }
}

/// An API key field backed by Keychain with monochrome saved indicator and reveal toggle.
struct KeyField: View {
    var model: AppModel
    var title: String
    var account: String
    var identifier: String
    @State private var key = ""
    @State private var saved = ""
    @State private var loadedAccount = ""
    @State private var refused: OSStatus?

    var body: some View {
        VoxtSecretField(
            label: title,
            placeholder: title,
            text: $key,
            savedLabel: L("Saved"),
            isSaved: !saved.isEmpty && refused == nil,
            identifier: identifier
        )
        .task(id: account) {
            loadedAccount = account
            key = model.keys.key(account) ?? ""
            saved = key
            refused = nil
        }
        .onChange(of: key) { _, value in
            guard loadedAccount == account else { return }
            guard value != saved else {
                refused = nil
                return
            }
            refused = model.saveKey(value, for: account)
            if refused == nil {
                saved = value
            }
        }
        if let refused {
            VoxtNotice(
                tone: .warning,
                message: L("The key could not be saved in this iPhone's Keychain (error %d).", Int(refused))
            )
        }
    }
}

struct SpeechSettings: View {
    @ObservedObject var model: AppModel
    @State private var testing = false
    @State private var testResult: String?
    @State private var testSucceeded = false
    @State private var testTask: Task<Void, Never>?
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        let speech = $model.settings.speech
        let preset = model.speechPreset
        Form {
            Section {
                Picker(L("Speech model"), selection: speech.engine) {
                    Text(L("On this iPhone")).tag(SpeechEngineKind.onDevice)
                        .accessibilityIdentifier("speech.onDevice")
                    Text(L("Remote speech service")).tag(SpeechEngineKind.remote)
                        .accessibilityIdentifier("speech.remote")
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
            Section {
                LanguagePicker(
                    model: model,
                    title: L("Main language"),
                    code: $model.settings.general.mainLanguage,
                    automatic: true
                )
            }
            switch model.settings.speech.engine {
            case .onDevice:
                Section {
                    Toggle(L("Only on this iPhone"), isOn: speech.requireOffline)
                } footer: {
                    Text(L("Uses Apple's speech recognition. With \"Only on this iPhone\" the audio never leaves the device; a language the iPhone cannot recognise offline then fails instead. Voxt's own speech models on the iPhone come in a later version."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            case .remote:
                Section {
                    if !model.speechPresets.isEmpty {
                        Picker(L("Service"), selection: speech.preset) {
                            ForEach(model.speechPresets) { Text($0.name).tag($0.id) }
                        }
                        .accessibilityIdentifier("speech.service")
                    }

                    VoxtLabeledField(
                        label: L("API address"),
                        placeholder: preset?.endpoint ?? L("Address, default https://api.openai.com/v1"),
                        text: speech.endpoint,
                        identifier: "speech.endpoint"
                    )

                    VoxtLabeledField(
                        label: L("Model"),
                        placeholder: preset?.defaultModel ?? L("Model, default gpt-4o-mini-transcribe"),
                        text: speech.model,
                        identifier: "speech.model"
                    )

                    if let models = preset?.models, !models.isEmpty {
                        Picker(L("Suggested models"), selection: speech.model) {
                            Text(L("Default")).tag("")
                            ForEach(models, id: \.self) { Text($0).tag($0) }
                        }
                    }

                    if preset?.appID == true {
                        VoxtLabeledField(
                            label: L("App ID (optional)"),
                            placeholder: L("App ID (optional)"),
                            text: speech.appID
                        )
                    }
                } footer: {
                    Text(L("Leave the address and the model empty to use the service's defaults."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                Section {
                    KeyField(
                        model: model,
                        title: L("API key"),
                        account: KeyAccount.speech(model.settings.speech.preset),
                        identifier: "speech.key"
                    )
                    if let url = preset?.keyURL.flatMap(URL.init(string:)) {
                        Link(destination: url) {
                            HStack {
                                Text(L("Get an API key"))
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Spacer()
                                Image(systemName: "arrow.up.right")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        }
                    }
                }

                Section {
                    Button {
                        testTask?.cancel()
                        testTask = Task { await test() }
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            if testing {
                                ProgressView().controlSize(.small)
                            }
                            Text(testing ? L("Testing…") : L("Test connection"))
                        }
                    }
                    .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                    .disabled(testing)
                    .accessibilityIdentifier("speech.test")
                    .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                    .listRowBackground(Color.clear)

                    if let testResult {
                        VoxtNotice(
                            tone: testSucceeded ? .neutral : .error,
                            message: testResult,
                            messageIdentifier: "speech.result"
                        )
                        .listRowInsets(EdgeInsets(top: 4, leading: 0, bottom: 4, trailing: 0))
                        .listRowBackground(Color.clear)
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Speech models"))
        .onChange(of: model.settings.speech.preset) { _, _ in
            resetTest()
            model.settings.speech.endpoint = ""
            model.settings.speech.model = ""
            model.settings.speech.appID = ""
        }
        .onChange(of: model.settings.speech.engine) { _, _ in
            resetTest()
        }
        .onDisappear {
            resetTest(clearResult: false)
        }
    }

    private func resetTest(clearResult: Bool = true) {
        testTask?.cancel()
        testTask = nil
        testing = false
        if clearResult {
            testResult = nil
            testSucceeded = false
        }
    }

    private func test() async {
        testing = true
        defer {
            if !Task.isCancelled {
                testing = false
            }
        }
        do {
            let result = try await model.core.testSpeech(model.settings.speech.provider(keys: model.keys))
            guard !Task.isCancelled else { return }
            testSucceeded = true
            testResult = L("Connected in %d ms.", result.latencyMillis)
        } catch {
            guard !Task.isCancelled else { return }
            testSucceeded = false
            testResult = L("Not connected: %@", error.localizedDescription)
        }
    }
}

struct FeatureSettingsView: View {
    var title: String
    @Binding var feature: AppSettings.FeatureSettings
    var structure: Bool
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                Toggle(L("Clean up speech"), isOn: $feature.cleanup)
                if structure {
                    Toggle(L("Lists and paragraphs"), isOn: $feature.structure)
                        .disabled(!feature.cleanup)
                }
            } footer: {
                Text(L("The language model removes fillers and false starts and fixes punctuation, without changing what you said."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            PromptSection(prompt: $feature.prompt)
        }
        .voxtGroupedSurface()
        .navigationTitle(title)
    }
}

struct TranslateSettings: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Form {
            Section {
                LanguagePicker(model: model, title: L("Translate into"), code: $model.settings.translate.targetLanguage, automatic: false)
                Toggle(L("Clean up speech"), isOn: $model.settings.translate.cleanup)
            }
            PromptSection(prompt: $model.settings.translate.prompt)
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Translate"))
    }
}

struct PromptSection: View {
    @Binding var prompt: String
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Section {
            VoxtTextArea(
                text: $prompt,
                placeholder: L("Added to Voxt's rules for this feature, for example \"Write numbers as digits\"."),
                minHeight: 112
            )
            .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
            .listRowBackground(Color.clear)
        } header: {
            VoxtSectionHeader(L("Your rules"))
                .textCase(nil)
        }
    }
}

/// Reads and formats the app's semantic version and build number (e.g. `"2.0.0 (35)"`).
public enum AppBuildInfo {
    public static func format(shortVersion: String?, build: String?) -> String {
        let short = shortVersion?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let num = build?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        switch (short.isEmpty, num.isEmpty) {
        case (false, false): return "\(short) (\(num))"
        case (false, true): return short
        case (true, false): return "Build \(num)"
        case (true, true): return "—"
        }
    }

    public static func currentDisplay(in bundle: Bundle = .main) -> String {
        format(
            shortVersion: bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
            build: bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String
        )
    }

    public static var currentDisplay: String {
        currentDisplay(in: .main)
    }
}

/// Multilingual search matcher for the ~100 supported languages (English, Chinese, native, ISO code).
public enum LanguageSearch {
    public static func matches(_ language: Language, query: String) -> Bool {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return true }
        return language.name.localizedCaseInsensitiveContains(q)
            || language.chinese.localizedCaseInsensitiveContains(q)
            || (language.native?.localizedCaseInsensitiveContains(q) ?? false)
            || language.code.localizedCaseInsensitiveContains(q)
    }
}

struct LanguagePicker: View {
    @ObservedObject var model: AppModel
    var title: String
    @Binding var code: String
    var automatic: Bool

    var body: some View {
        NavigationLink {
            LanguagePickerList(model: model, title: title, code: $code, automatic: automatic)
        } label: {
            VoxtSettingRow(title: title, value: selectedLabel)
        }
    }

    private var selectedLabel: String {
        if code.isEmpty && automatic {
            return L("Same as this iPhone")
        }
        return model.languageName(code)
    }
}

private struct LanguagePickerList: View {
    @ObservedObject var model: AppModel
    var title: String
    @Binding var code: String
    var automatic: Bool
    @State private var search = ""
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var filtered: [Language] {
        model.languages.filter { LanguageSearch.matches($0, query: search) }
    }

    var body: some View {
        List {
            if automatic && (search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                             || L("Same as this iPhone").localizedCaseInsensitiveContains(search)) {
                Button {
                    code = ""
                    VoxtHaptics.selection()
                    dismiss()
                } label: {
                    HStack {
                        Text(L("Same as this iPhone"))
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Spacer()
                        if code.isEmpty {
                            Image(systemName: "checkmark")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.colors.ink.color)
                        }
                    }
                }
            }
            ForEach(filtered) { language in
                Button {
                    code = language.code
                    VoxtHaptics.selection()
                    dismiss()
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(language.displayName(chinese: showsChinese))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            if let native = language.native, !native.isEmpty,
                               native != language.displayName(chinese: showsChinese) {
                                Text(native)
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        }
                        Spacer()
                        if code == language.code {
                            Image(systemName: "checkmark")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.colors.ink.color)
                        }
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: L("Search languages"))
        .navigationTitle(title)
    }
}

struct OtherLanguages: View {
    @ObservedObject var model: AppModel
    @State private var search = ""
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        let chosen = Set(model.settings.general.otherLanguages)
        List(model.languages.filter { LanguageSearch.matches($0, query: search) }) { language in
            Button {
                if chosen.contains(language.code) {
                    model.settings.general.otherLanguages.removeAll { $0 == language.code }
                } else {
                    model.settings.general.otherLanguages.append(language.code)
                }
            } label: {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(language.displayName(chinese: showsChinese))
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        if let native = language.native, !native.isEmpty,
                           native != language.displayName(chinese: showsChinese) {
                            Text(native)
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    Spacer()
                    if chosen.contains(language.code) {
                        Image(systemName: "checkmark")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.colors.ink.color)
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: L("Search languages"))
        .navigationTitle(L("Other languages I speak"))
    }
}
