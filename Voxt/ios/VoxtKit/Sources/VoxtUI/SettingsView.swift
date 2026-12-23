import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Settings: concise ASR -> LLM -> Keyboard hierarchy with collapsible personalisation,
/// native search, and a desktop sync extension slot.
struct SettingsView: View {
    @ObservedObject var model: AppModel
    @State private var search = ""
    @State private var copiedVersion = false
    @State private var includeExportKeys = false
    @State private var exportedLibraryURL: URL?
    @State private var exportLibraryError: String?
    @State private var versionTapCount = 0
    @State private var lastVersionTap = Date.distantPast
    @State private var developerUnlockedNotice = false
    @State private var confirmResetStep1 = false
    @State private var confirmResetStep2 = false
    @State private var resetCompletedNotice = false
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
        matches(L("Dictionary"), L("Snippets"), L("Terms"), L("Speech context"), L("Cleanup rules"))
    }

    private var showICloudSection: Bool {
        matches(
            L("iCloud sync"),
            L("Import settings…"),
            L("Export & share settings…"),
            "icloud", "keychain", "sync", "backup", "mac", "airdrop", "import", "export", "library",
            "钥匙串", "同步", "备份", "云", "电脑", "导入", "导出", "迁移"
        )
    }

    private var showDeveloperSection: Bool {
        matches(L("Developer options"), "developer", "prompt", "streaming", "headstart", "开发者", "提示词")
    }

    private var showDiagnosticsSection: Bool {
        matches(L("Debug diagnostics"), L("Diagnostics"), "debug", "log", "telemetry", "trace")
    }

    private var showAboutSection: Bool {
        matches(
            L("Check for updates"), L("Open source licenses"), L("Version"),
            "update", "testflight", "license", "open source", "acknowledgements", "version",
            "更新", "检查更新", "开源", "协议", "致谢", "版本"
        )
    }

    private var showResetSection: Bool {
        matches(
            L("Reset all data…"),
            L("Clear history, recordings, and lifetime voice milestones"),
            "reset", "clear", "erase", "wipe", "milestone", "stats", "insights", "data",
            "重置", "清空", "清零", "战绩", "里程碑", "数据"
        )
    }

    private var hasAnyMatch: Bool {
        showPipelineSection || showFeaturesSection || showLanguagesSection || showDictionarySection || showICloudSection || showDeveloperSection || showDiagnosticsSection || showResetSection || showAboutSection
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
                                statusActive: model.llmReady,
                                valueLineLimit: nil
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
                                value: model.keyboardSettingsStatusLabel,
                                statusActive: model.keyboardSettingsStatusActive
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
                            FeatureSettingsView(
                                title: L("Transcribe"),
                                feature: $model.settings.transcribe,
                                structure: true,
                                showFormatting: true,
                                showChineseSpacing: TranscribeFormattingVisibility.shouldShowChineseSpacing(
                                    uiLanguage: model.settings.general.language,
                                    mainLanguage: model.settings.mainLanguage(),
                                    otherLanguages: model.settings.general.otherLanguages,
                                    chineseSpacing: model.settings.transcribe.chineseSpacing
                                )
                            )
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
                        NavigationLink {
                            DictionarySettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Dictionary"),
                                value: dictionarySummary
                            )
                        }
                        .accessibilityIdentifier("settings.dictionary")

                        NavigationLink {
                            SnippetSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Snippets"),
                                value: model.settings.snippets.isEmpty ? nil : "\(model.settings.snippets.count)"
                            )
                        }
                        .accessibilityIdentifier("settings.snippets")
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

            if showICloudSection {
                Section {
                    Toggle(
                        isOn: Binding(
                            get: { model.iCloudSyncEnabled },
                            set: { model.setICloudSyncEnabled($0) }
                        )
                    ) {
                        VoxtSettingRow(
                            title: L("iCloud sync"),
                            subtitle: model.iCloudSyncEnabled
                                ? L("Keys encrypted via iCloud Keychain; settings sync across iPhone & iPad")
                                : L("Stored only on this iPhone"),
                            subtitleLineLimit: nil
                        )
                    }
                    .accessibilityIdentifier("settings.icloudSync")

                    Button {
                        model.choosingLibrary = true
                    } label: {
                        HStack {
                            VoxtSettingRow(
                                title: L("Import settings…"),
                                subtitle: L("Supports .voxtlibrary files from Mac (Settings → Storage) or another iPhone"),
                                subtitleLineLimit: nil
                            )
                            Spacer()
                            if model.readingLibrary {
                                ProgressView().controlSize(.small)
                            } else {
                                Image(systemName: "square.and.arrow.down")
                                    .font(.system(size: 15, weight: .medium))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        }
                    }
                    .buttonStyle(.plain)
                    .disabled(model.readingLibrary)
                    .accessibilityIdentifier("settings.library.import")

                    Button {
                        exportLibraryError = nil
                        Task {
                            do {
                                exportedLibraryURL = try await model.exportLibrary(includeKeys: includeExportKeys)
                            } catch {
                                exportLibraryError = error.localizedDescription
                            }
                        }
                    } label: {
                        HStack {
                            VoxtSettingRow(
                                title: L("Export & share settings…")
                            )
                            Spacer()
                            if model.exportingLibrary {
                                ProgressView().controlSize(.small)
                            } else {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.system(size: 15, weight: .medium))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        }
                    }
                    .buttonStyle(.plain)
                    .disabled(model.exportingLibrary)
                    .accessibilityIdentifier("settings.library.export")

                    Toggle(isOn: $includeExportKeys) {
                        VoxtSettingRow(
                            title: L("Include API keys in export"),
                            subtitle: L("Includes plain-text keys when on; resets automatically after sharing"),
                            subtitleLineLimit: nil
                        )
                    }
                    .disabled(model.exportingLibrary)
                    .accessibilityIdentifier("settings.library.keys")

                    if includeExportKeys {
                        Text(L("The exported file will hold your API keys in plain text. Send it only to your own devices via AirDrop, and delete it once imported."))
                            .voxtText(.footnote)
                            .foregroundStyle(.red)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    if let exportLibraryError {
                        Text(L("Could not export the settings: %@", exportLibraryError))
                            .voxtText(.footnote)
                            .foregroundStyle(.red)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                } header: {
                    VoxtSectionHeader(L("Sync & backup"))
                        .textCase(nil)
                }
            }

            if showDeveloperSection || showDiagnosticsSection {
                Section {
                    if showDeveloperSection {
                        NavigationLink {
                            DeveloperSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Developer options")
                            )
                        }
                        .accessibilityIdentifier("settings.developer")
                    }

                    if showDiagnosticsSection {
                        NavigationLink {
                            DiagnosticsSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Debug diagnostics"),
                                value: model.settings.diagnostics.enabled ? L("On") : L("Off")
                            )
                        }
                        .accessibilityIdentifier("settings.diagnostics")
                    }
                }
            }

            if showAboutSection {
                Section {
                    if query.isEmpty || matches(L("Check for updates"), "update", "testflight", "更新", "检查更新", "版本") {
                        Button {
                            VoxtHaptics.lightImpact()
                            if model.availableAppUpdate != nil {
                                model.showAppUpdateSheet = true
                            } else {
                                Task { await model.checkForAppUpdatesNow(presentSheetIfAvailable: true) }
                            }
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                Text(L("Check for updates"))
                                    .font(.system(size: 15, weight: .medium))
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Spacer(minLength: VoxtSpacing.sp2)
                                switch model.appUpdateState {
                                case .checking:
                                    ProgressView()
                                        .controlSize(.small)
                                case .checked(let availability, _):
                                    if let release = availability.availableRelease {
                                        HStack(spacing: 6) {
                                            Circle()
                                                .fill(theme.colors.ink.color)
                                                .frame(width: 6, height: 6)
                                            Text(L("Build %d available", release.latestBuild))
                                                .font(.system(size: 13.5, weight: .regular))
                                                .foregroundStyle(theme.colors.textPrimary.color)
                                            Image(systemName: "chevron.right")
                                                .font(.system(size: 11, weight: .semibold))
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                    } else {
                                        Text(L("Up to date"))
                                            .font(.system(size: 13.5, weight: .regular))
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                case .failed:
                                    Text(L("Check failed"))
                                        .font(.system(size: 13.5, weight: .regular))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                case .idle:
                                    Image(systemName: "chevron.right")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("settings.checkForUpdates")
                    }

                    if query.isEmpty || matches(L("Open source licenses"), "license", "open source", "acknowledgements", "开源", "协议", "致谢") {
                        NavigationLink {
                            OpenSourceLicensesView()
                        } label: {
                            VoxtSettingRow(
                                title: L("Open source licenses")
                            )
                        }
                        .accessibilityIdentifier("settings.openSourceLicenses")
                    }

                    if query.isEmpty || matches(L("Version"), "version", "版本") {
                        Button {
                            Clipboard.copy("Voxt \(AppBuildInfo.currentDisplay)")
                            VoxtHaptics.lightImpact()
                            copiedVersion = true
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                copiedVersion = false
                            }
                        } label: {
                            VoxtSettingRow(
                                title: L("Version"),
                                value: copiedVersion ? L("Copied") : AppBuildInfo.currentDisplay
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("settings.version")
                    }
                } footer: {
                    if query.isEmpty {
                        Text(L("On-device models run offline. Remote services receive only the audio or text you route to them; API keys live in Apple Keychain."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }

            if showResetSection {
                Section {
                    Button(role: .destructive) {
                        VoxtHaptics.selection()
                        confirmResetStep1 = true
                    } label: {
                        VoxtSettingRow(
                            title: L("Reset all data…"),
                            subtitle: resetCompletedNotice
                                ? L("Reset complete")
                                : L("Keeps model settings and API keys; clearing History keeps milestones"),
                            subtitleLineLimit: nil,
                            titleColor: .red
                        )
                        .contentShape(Rectangle())
                    }
                    .accessibilityIdentifier("settings.resetAllData")
                }
            }

            if query.isEmpty {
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
        .navigationDestination(isPresented: $model.openKeyboardSettingsRequested) {
            KeyboardSettings(model: model, focusMicToggle: true)
        }
        .onDisappear { AppModel.removeExports() }
        .confirmationDialog(
            L("Reset all voice data and milestones?"),
            isPresented: $confirmResetStep1,
            titleVisibility: .visible
        ) {
            Button(L("Continue…"), role: .destructive) {
                confirmResetStep2 = true
            }
        } message: {
            Text(L("This permanently deletes all transcripts, saved audio recordings, diagnostic logs, and your lifetime voice milestones. Model settings and API keys are kept."))
        }
        .alert(L("Permanently reset everything?"), isPresented: $confirmResetStep2) {
            Button(L("Cancel"), role: .cancel) {}
            Button(L("Reset everything"), role: .destructive) {
                model.resetAllData()
                VoxtHaptics.lightImpact()
                resetCompletedNotice = true
                Task {
                    try? await Task.sleep(for: .seconds(2.5))
                    resetCompletedNotice = false
                }
            }
        } message: {
            Text(L("All transcripts, audio recordings, and lifetime voice milestones will be permanently wiped to zero. This cannot be undone."))
        }
        #if os(iOS)
        .sheet(isPresented: Binding(
            get: { exportedLibraryURL != nil },
            set: { if !$0 {
                exportedLibraryURL = nil
                includeExportKeys = false
                AppModel.removeExports()
            } }
        )) {
            if let url = exportedLibraryURL {
                LibraryShareSheet(url: url) {
                    exportedLibraryURL = nil
                    includeExportKeys = false
                    AppModel.removeExports()
                }
                .presentationDetents([.medium, .large])
            }
        }
        #endif
    }

    private var llmRowValue: String {
        let modelID = model.settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
        if !modelID.isEmpty {
            return model.llmDisplayName + "\n" + modelID // own line, so a long service name never splits the model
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
    @AppStorage("voxt.history.showTimings") private var showHistoryTimings = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
            Section {
                Toggle(isOn: $model.settings.developer.liveStreamingEnabled) {
                    VoxtSettingRow(
                        title: L("Live streaming recognition"),
                        subtitle: L("Applies to streaming remote services and on-device ANE; falls back to full-clip recognition otherwise"),
                        subtitleLineLimit: nil
                    )
                }
                Toggle(isOn: $model.settings.developer.speculativeHeadStartEnabled) {
                    VoxtSettingRow(
                        title: L("Speculative pre-cleanup"),
                        subtitle: L("Cuts post-stop wait, but frequent pauses can increase language model API calls"),
                        subtitleLineLimit: nil
                    )
                }
                Toggle(isOn: $model.settings.developer.predictedOutputsEnabled) {
                    VoxtSettingRow(
                        title: L("Predicted outputs (OpenAI)"),
                        subtitle: L("Sends the ASR draft as a reference so OpenAI reuses unchanged words; supported non-reasoning models only"),
                        subtitleLineLimit: nil
                    )
                }
            } header: {
                VoxtSectionHeader(L("Latency & pipeline"))
                    .textCase(nil)
            }

            Section {
                Toggle(isOn: $showHistoryTimings) {
                    VoxtSettingRow(
                        title: L("Show timings in History")
                    )
                }
            } header: {
                VoxtSectionHeader(L("History & timings"))
                    .textCase(nil)
            }

            Section {
                NavigationLink {
                    DeveloperPromptOverrideView(
                        model: model,
                        title: L("Transcribe system prompt"),
                        isTranslate: false,
                        overrideText: $model.settings.developer.transcribeSystemPromptOverride
                    )
                } label: {
                    VoxtSettingRow(
                        title: L("Transcribe system prompt"),
                        value: model.settings.developer.transcribeSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? L("Built-in")
                            : L("Overridden")
                    )
                }

                NavigationLink {
                    DeveloperPromptOverrideView(
                        model: model,
                        title: L("Translate system prompt"),
                        isTranslate: true,
                        overrideText: $model.settings.developer.translateSystemPromptOverride
                    )
                } label: {
                    VoxtSettingRow(
                        title: L("Translate system prompt"),
                        value: model.settings.developer.translateSystemPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? L("Built-in")
                            : L("Overridden")
                    )
                }
            } header: {
                VoxtSectionHeader(L("Built-in system prompts"))
                    .textCase(nil)
            } footer: {
                Text(L("Shared with desktop Voxt. Filling this replaces the built-in instructions completely; leave empty to restore default."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Section {
                NavigationLink {
                    FeatureSettingsView(
                        title: L("Transcribe"),
                        feature: $model.settings.transcribe,
                        structure: true,
                        showFormatting: true,
                        showChineseSpacing: TranscribeFormattingVisibility.shouldShowChineseSpacing(
                            uiLanguage: model.settings.general.language,
                            mainLanguage: model.settings.mainLanguage(),
                            otherLanguages: model.settings.general.otherLanguages,
                            chineseSpacing: model.settings.transcribe.chineseSpacing
                        )
                    )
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
                VoxtSectionHeader(L("Additional prompt rules"))
                    .textCase(nil)
            } footer: {
                Text(L("Appended after the built-in template without overriding core instructions."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .fixedSize(horizontal: false, vertical: true)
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
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Developer options"))
    }
}

private struct DeveloperPromptOverrideView: View {
    @ObservedObject var model: AppModel
    let title: String
    let isTranslate: Bool
    @Binding var overrideText: String

    @State private var builtIn = ComposePromptsResult()
    @State private var previewChinese = true
    @State private var copiedBuiltIn = false
    @Environment(\.voxtTheme) private var theme

    private var activeBuiltInPrompt: String {
        if isTranslate {
            return previewChinese ? builtIn.translateZH : builtIn.translateEN
        }
        return previewChinese ? builtIn.transcribeZH : builtIn.transcribeEN
    }

    private var hasOverride: Bool {
        !overrideText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        Form {
            Section {
                TextEditor(text: $overrideText)
                    .font(.system(size: 13, design: .monospaced))
                    .frame(minHeight: 170)

                if !hasOverride {
                    Button {
                        overrideText = activeBuiltInPrompt
                        VoxtHaptics.lightImpact()
                    } label: {
                        VoxtSettingRow(title: L("Copy built-in template into editor"))
                    }
                    .disabled(activeBuiltInPrompt.isEmpty)
                } else {
                    Button(role: .destructive) {
                        overrideText = ""
                        VoxtHaptics.lightImpact()
                    } label: {
                        Text(L("Restore built-in template"))
                    }
                }
            } header: {
                VoxtSectionHeader(L("Custom system prompt override"))
                    .textCase(nil)
            } footer: {
                Text(L("When non-empty, this replaces the entire built-in system prompt for both the app and keyboard."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                Picker(L("Template language"), selection: $previewChinese) {
                    Text(L("Simplified Chinese")).tag(true)
                    Text(L("English")).tag(false)
                }
                .pickerStyle(.segmented)

                if activeBuiltInPrompt.isEmpty {
                    ProgressView()
                } else {
                    Text(activeBuiltInPrompt)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .textSelection(.enabled)
                        .padding(.vertical, 4)

                    Button {
                        Clipboard.copy(activeBuiltInPrompt)
                        VoxtHaptics.lightImpact()
                        copiedBuiltIn = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copiedBuiltIn = false
                        }
                    } label: {
                        VoxtSettingRow(title: copiedBuiltIn ? L("Copied") : L("Copy built-in template"))
                    }
                }
            } header: {
                VoxtSectionHeader(L("Active built-in template"))
                    .textCase(nil)
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(title)
        .task {
            previewChinese = AppLocalization.isChinese(model.settings.general.language) || model.settings.mainLanguage().hasPrefix("zh")
            builtIn = await model.loadDefaultComposePrompts()
        }
    }
}

struct DiagnosticsSettings: View {
    @ObservedObject var model: AppModel
    @State private var copied = false
    @State private var pendingOptIn: OptInKind?
    @State private var eventCount = DiagnosticsLog.shared.count
    @State private var timeRange: DiagnosticsTimeRange = .last30Minutes
    @AppStorage("voxt.diagnostics.anonymizeBeforeShare") private var anonymizeBeforeShare = false
    @State private var exportingBundle = false
    @State private var shareItem: ShareBundleItem?
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.voxtTheme) private var theme

    private struct ShareBundleItem: Identifiable {
        let id = UUID()
        let url: URL
    }

    private enum OptInKind: Identifiable {
        case text
        case prompts
        case audio

        var id: Self { self }
    }

    var body: some View {
        Form {
            Section {
                Toggle(L("Enable debug logging"), isOn: $model.settings.diagnostics.enabled)
                    .accessibilityIdentifier("diagnostics.enabled")
            } footer: {
                Text(L("Default debug logging records only timings, character counts, and error codes—never your text, prompts, or audio."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            if model.settings.diagnostics.enabled {
                Section {
                    Toggle(
                        L("Include text content"),
                        isOn: Binding(
                            get: { model.settings.diagnostics.includeTextContent },
                            set: { next in
                                if next { pendingOptIn = .text } else { model.settings.diagnostics.includeTextContent = false }
                            }
                        )
                    )
                    Toggle(
                        L("Include prompt rules"),
                        isOn: Binding(
                            get: { model.settings.diagnostics.includePrompts },
                            set: { next in
                                if next { pendingOptIn = .prompts } else { model.settings.diagnostics.includePrompts = false }
                            }
                        )
                    )
                    Toggle(
                        L("Include audio diagnostics"),
                        isOn: Binding(
                            get: { model.settings.diagnostics.includeAudioDiagnostics },
                            set: { next in
                                if next { pendingOptIn = .audio } else { model.settings.diagnostics.includeAudioDiagnostics = false }
                            }
                        )
                    )
                } header: {
                    VoxtSectionHeader(L("Sensitive capture (opt-in)"))
                        .textCase(nil)
                } footer: {
                    Text(L("API keys and auth tokens are always stripped even when sensitive capture is enabled."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                Section {
                    VoxtSettingRow(title: L("Recorded events"), value: "\(eventCount)")

                    Picker(L("Time range"), selection: $timeRange) {
                        Text(L("Last 5 min")).tag(DiagnosticsTimeRange.last5Minutes)
                        Text(L("Last 30 min")).tag(DiagnosticsTimeRange.last30Minutes)
                        Text(L("Last 2 hours")).tag(DiagnosticsTimeRange.last2Hours)
                        Text(L("Today")).tag(DiagnosticsTimeRange.today)
                        Text(L("All")).tag(DiagnosticsTimeRange.all)
                    }

                    Toggle(L("Anonymize personal info"), isOn: $anonymizeBeforeShare)
                        .accessibilityIdentifier("diagnostics.anonymize")

                    Button {
                        guard !exportingBundle else { return }
                        exportingBundle = true
                        Task {
                            defer { exportingBundle = false }
                            if let url = await model.exportDiagnosticBundle(
                                timeRange: timeRange,
                                anonymize: anonymizeBeforeShare
                            ) {
                                eventCount = model.totalDiagnosticEventCount
                                VoxtHaptics.selection()
                                shareItem = ShareBundleItem(url: url)
                            }
                        }
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            if exportingBundle {
                                ProgressView()
                                    .controlSize(.small)
                            } else {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.system(size: 14, weight: .semibold))
                            }
                            Text(L("Share debug bundle (.zip)"))
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .disabled(exportingBundle)
                    .listRowInsets(EdgeInsets(top: 8, leading: 0, bottom: 8, trailing: 0))
                    .listRowBackground(Color.clear)
                    .accessibilityIdentifier("diagnostics.exportBundle")

                    Button {
                        Task {
                            model.ingestPendingKeyboardHistory()
                            let prompts = model.settings.diagnostics.includePrompts ? await model.loadDefaultComposePrompts() : nil
                            Clipboard.copy(model.diagnosticReport(
                                timeRange: timeRange,
                                prompts: prompts,
                                anonymize: anonymizeBeforeShare,
                                compactPrompts: true
                            ))
                            eventCount = model.totalDiagnosticEventCount
                            VoxtHaptics.success()
                            copied = true
                            try? await Task.sleep(for: .seconds(1.5))
                            copied = false
                        }
                    } label: {
                        VoxtSettingRow(title: copied ? L("Copied") : L("Copy compact log"))
                    }
                    .accessibilityIdentifier("diagnostics.copy")

                    Button(role: .destructive) {
                        model.clearDiagnostics()
                        eventCount = 0
                        shareItem = nil
                    } label: {
                        Text(L("Clear logs"))
                    }
                    .accessibilityIdentifier("diagnostics.clear")
                } footer: {
                    Text(L("One tap shares a single .zip with logs, settings, structured eval data, and recent audio (if opted in)—no manual copy or file picking needed."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Debug diagnostics"))
        .onAppear {
            model.ingestPendingKeyboardHistory()
            eventCount = model.totalDiagnosticEventCount
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                model.ingestPendingKeyboardHistory()
                eventCount = model.totalDiagnosticEventCount
            }
        }
        .onChange(of: model.settings.diagnostics.enabled) { _, _ in
            eventCount = model.totalDiagnosticEventCount
        }
        #if os(iOS)
        .sheet(item: $shareItem) { item in
            LibraryShareSheet(url: item.url) {
                shareItem = nil
            }
            .ignoresSafeArea()
        }
        #endif
        .alert(item: $pendingOptIn) { kind in
            Alert(
                title: Text(alertTitle(for: kind)),
                message: Text(alertMessage(for: kind)),
                primaryButton: .default(Text(L("Enable"))) {
                    switch kind {
                    case .text: model.settings.diagnostics.includeTextContent = true
                    case .prompts: model.settings.diagnostics.includePrompts = true
                    case .audio: model.settings.diagnostics.includeAudioDiagnostics = true
                    }
                },
                secondaryButton: .cancel(Text(L("Cancel")))
            )
        }
    }

    private func alertTitle(for kind: OptInKind) -> String {
        switch kind {
        case .text: return L("Include text content in logs?")
        case .prompts: return L("Include prompt rules in logs?")
        case .audio: return L("Include audio diagnostics?")
        }
    }

    private func alertMessage(for kind: OptInKind) -> String {
        switch kind {
        case .text:
            return L("Copied diagnostic logs will contain your recognized and cleaned text. Only turn this on when sharing a reproduction you are comfortable disclosing.")
        case .prompts:
            return L("Copied diagnostic logs will contain your custom prompt rules. Only turn this on when debugging formatting behavior.")
        case .audio:
            return L("Allows attaching recent recordings when troubleshooting speech recognition issues. Turn off when finished.")
        }
    }
}

struct LanguageModelSettings: View {
    @ObservedObject var model: AppModel
    @State private var testing = false
    @State private var testResult: String?
    @State private var testSucceeded = false
    @State private var testTask: Task<Void, Never>?
    @State private var showingAddSheet = false
    @Environment(\.voxtTheme) private var theme

    private var activeID: String {
        model.settings.languageModel.preset
    }

    private var isCustomActive: Bool {
        SavedProviderProfile.isCustomID(activeID)
    }

    private var savedProfiles: [SavedProviderProfile] {
        model.settings.savedLanguageModels
    }

    private var customLabelBinding: Binding<String> {
        Binding(
            get: { model.settings.activeLanguageModelProfile.label },
            set: { model.updateActiveLanguageModelLabel($0) }
        )
    }

    private func profileSubtitle(for profile: SavedProviderProfile) -> String {
        let modelText = profile.model.isEmpty
            ? (model.presets.first(where: { $0.id == profile.preset })?.defaultModel ?? profile.endpoint)
            : profile.model
        if SavedProviderProfile.isCustomID(profile.id) {
            return modelText.isEmpty ? L("OpenAI-compatible") : "\(modelText) · \(L("OpenAI-compatible"))"
        }
        return modelText
    }

    var body: some View {
        let lm = $model.settings.languageModel
        let preset = model.preset
        Form {
            if !savedProfiles.isEmpty {
                Section {
                    ForEach(savedProfiles) { profile in
                        Button {
                            guard profile.id != activeID else { return }
                            resetTest()
                            model.selectLanguageModel(id: profile.id)
                            VoxtHaptics.selection()
                        } label: {
                            HStack(spacing: VoxtSpacing.sp3) {
                                Image(systemName: profile.id == activeID ? "checkmark" : "")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(theme.colors.ink.color)
                                    .frame(width: 16)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(model.displayName(forLanguageModelProfile: profile))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    let subtitle = profileSubtitle(for: profile)
                                    if !subtitle.isEmpty {
                                        Text(subtitle)
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                            .lineLimit(1)
                                    }
                                }
                                Spacer()
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                    .onDelete { offsets in
                        let ids = offsets.compactMap { savedProfiles.indices.contains($0) ? savedProfiles[$0].id : nil }
                        for id in ids {
                            model.removeSavedLanguageModel(id: id)
                        }
                    }
                } header: {
                    VoxtSectionHeader(L("Saved services"))
                        .textCase(nil)
                }
            }

            Section {
                if isCustomActive {
                    VoxtLabeledField(
                        label: L("Name"),
                        placeholder: model.displayName(forLanguageModelProfile: model.settings.activeLanguageModelProfile),
                        text: customLabelBinding,
                        identifier: "lm.label"
                    )
                }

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
            } header: {
                VoxtSectionHeader(model.displayName(forLanguageModelProfile: model.settings.activeLanguageModelProfile))
                    .textCase(nil)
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
                VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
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

                    if let testResult {
                        VoxtNotice(
                            tone: testSucceeded ? .neutral : .error,
                            message: testResult,
                            messageIdentifier: "lm.result"
                        )
                    }
                }
                .listRowInsets(EdgeInsets(top: 6, leading: 2, bottom: 10, trailing: 2))
                .listRowBackground(Color.clear)
                .listRowSeparator(.hidden)
            }

            if isCustomActive || savedProfiles.count >= 2 {
                Section {
                    Button(role: .destructive) {
                        resetTest()
                        model.removeSavedLanguageModel(id: activeID)
                    } label: {
                        Text(L("Remove service"))
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Language models"))
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button {
                    showingAddSheet = true
                } label: {
                    Image(systemName: "plus")
                }
                .accessibilityLabel(L("Add service"))
                .accessibilityIdentifier("lm.addService")
            }
        }
        .sheet(isPresented: $showingAddSheet) {
            AddLanguageModelSheet(model: model) {
                resetTest()
            }
        }
        .onChange(of: model.settings.languageModel.baseURL) { _, _ in
            model.syncCurrentLanguageModelProfile()
        }
        .onChange(of: model.settings.languageModel.model) { _, _ in
            model.syncCurrentLanguageModelProfile()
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
    @State private var showingAddSheet = false
    @Environment(\.voxtTheme) private var theme

    private var activeID: String {
        model.settings.speech.preset
    }

    private var isCustomActive: Bool {
        SavedProviderProfile.isCustomID(activeID)
    }

    private var savedProfiles: [SavedProviderProfile] {
        model.settings.savedSpeechServices
    }

    private var customLabelBinding: Binding<String> {
        Binding(
            get: { model.settings.activeSpeechProfile.label },
            set: { model.updateActiveSpeechLabel($0) }
        )
    }

    private func profileSubtitle(for profile: SavedProviderProfile) -> String {
        let modelText = profile.model.isEmpty
            ? (model.speechPresets.first(where: { $0.id == profile.preset })?.defaultModel ?? profile.endpoint)
            : profile.model
        if SavedProviderProfile.isCustomID(profile.id) {
            return modelText.isEmpty ? L("OpenAI-compatible") : "\(modelText) · \(L("OpenAI-compatible"))"
        }
        return modelText
    }

    private var speechContextTrailingStatus: String {
        switch model.speechContextCapability {
        case .unsupported:
            return L("Unsupported")
        case .supported, .sharedCap:
            return model.settings.activeSpeechContext != nil ? L("Set") : L("Empty")
        }
    }

    private var speechContextCrossLinkFooter: String {
        let name = model.speechDisplayName
        switch model.speechContextCapability {
        case .supported:
            return L("Used during speech recognition by %@.", name)
        case .sharedCap(let bytes):
            return L("Used during speech recognition. %@ shares an %d-byte limit with your terms—keep it brief.", name, bytes)
        case .unsupported:
            return L("Not supported by %@. Saved here if you switch speech engines.", name)
        }
    }

    var body: some View {
        let speech = $model.settings.speech
        let preset = model.speechPreset
        let engineModeBinding = Binding<SpeechEngineKind>(
            get: { model.settings.speech.engine == .remote ? .remote : .onDevice },
            set: { next in
                model.settings.speech.engine = next
            }
        )
        Form {
            Section {
                Picker(L("Speech model"), selection: engineModeBinding) {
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
            if model.settings.speech.engine != .remote {
                OnDeviceSpeechModelsListSection(model: model, manager: model.aneModelManager)
                switch model.settings.speech.effectiveLocalModel {
                case .appleSpeech:
                    Section {
                        Toggle(L("Only on this iPhone"), isOn: speech.requireOffline)
                    } header: {
                        VoxtSectionHeader(L("Apple Speech"))
                            .textCase(nil)
                    } footer: {
                        Text(L("Uses Apple's built-in speech recognition. With \"Only on this iPhone\" on, audio never leaves the device; a language the iPhone cannot recognise offline then fails instead."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                case .qwen3ASR17BANE:
                    Qwen3ASRANESettingsSection(
                        model: model,
                        manager: model.aneModelManager,
                        speechContextTrailingStatus: speechContextTrailingStatus,
                        speechContextCrossLinkFooter: speechContextCrossLinkFooter
                    )
                }
            } else {
                if !savedProfiles.isEmpty {
                    Section {
                        ForEach(savedProfiles) { profile in
                            Button {
                                guard profile.id != activeID else { return }
                                resetTest()
                                model.selectSpeechService(id: profile.id)
                                VoxtHaptics.selection()
                            } label: {
                                HStack(spacing: VoxtSpacing.sp3) {
                                    Image(systemName: profile.id == activeID ? "checkmark" : "")
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(theme.colors.ink.color)
                                        .frame(width: 16)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(model.displayName(forSpeechProfile: profile))
                                            .voxtText(.body)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                        let subtitle = profileSubtitle(for: profile)
                                        if !subtitle.isEmpty {
                                            Text(subtitle)
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                                .lineLimit(1)
                                        }
                                    }
                                    Spacer()
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                        .onDelete { offsets in
                            let ids = offsets.compactMap { savedProfiles.indices.contains($0) ? savedProfiles[$0].id : nil }
                            for id in ids {
                                model.removeSavedSpeechService(id: id)
                            }
                        }
                    } header: {
                        VoxtSectionHeader(L("Saved services"))
                            .textCase(nil)
                    }
                }

                Section {
                    if isCustomActive {
                        VoxtLabeledField(
                            label: L("Name"),
                            placeholder: model.displayName(forSpeechProfile: model.settings.activeSpeechProfile),
                            text: customLabelBinding,
                            identifier: "speech.label"
                        )
                    }

                    VoxtLabeledField(
                        label: L("API address"),
                        placeholder: (preset?.endpoint?.isEmpty == false ? preset?.endpoint : nil) ?? L("Address, default https://api.openai.com/v1"),
                        text: speech.endpoint,
                        identifier: "speech.endpoint"
                    )

                    VoxtLabeledField(
                        label: L("Model"),
                        placeholder: (preset?.defaultModel?.isEmpty == false ? preset?.defaultModel : nil) ?? L("Model, default gpt-4o-mini-transcribe"),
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
                } header: {
                    VoxtSectionHeader(model.displayName(forSpeechProfile: model.settings.activeSpeechProfile))
                        .textCase(nil)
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
                    NavigationLink {
                        DictionarySettings(model: model, focusSpeechContext: true)
                    } label: {
                        VoxtSettingRow(
                            title: L("Speech context"),
                            value: speechContextTrailingStatus
                        )
                    }
                    .accessibilityIdentifier("speech.contextCrossLink")
                } footer: {
                    Text(speechContextCrossLinkFooter)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                Section {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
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

                        if let testResult {
                            VoxtNotice(
                                tone: testSucceeded ? .neutral : .error,
                                message: testResult,
                                messageIdentifier: "speech.result"
                            )
                        }
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 2, bottom: 10, trailing: 2))
                    .listRowBackground(Color.clear)
                    .listRowSeparator(.hidden)
                }

                if isCustomActive || savedProfiles.count >= 2 {
                    Section {
                        Button(role: .destructive) {
                            resetTest()
                            model.removeSavedSpeechService(id: activeID)
                        } label: {
                            Text(L("Remove service"))
                        }
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Speech models"))
        .toolbar {
            if model.settings.speech.engine == .remote {
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        showingAddSheet = true
                    } label: {
                        Image(systemName: "plus")
                    }
                    .accessibilityLabel(L("Add service"))
                    .accessibilityIdentifier("speech.addService")
                }
            }
        }
        .sheet(isPresented: $showingAddSheet) {
            AddSpeechServiceSheet(model: model) {
                resetTest()
            }
        }
        .onChange(of: model.settings.speech.endpoint) { _, _ in
            model.syncCurrentSpeechProfile()
        }
        .onChange(of: model.settings.speech.model) { _, _ in
            model.syncCurrentSpeechProfile()
        }
        .onChange(of: model.settings.speech.appID) { _, _ in
            model.syncCurrentSpeechProfile()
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

/// Modal sheet for explicitly adding a new remote speech service (Cancel discards; Save commits).
private struct AddSpeechServiceSheet: View {
    @ObservedObject var model: AppModel
    var onSaved: () -> Void
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    @State private var presetID = "custom"
    @State private var label = ""
    @State private var endpoint = ""
    @State private var modelName = ""
    @State private var appID = ""
    @State private var apiKey = ""

    private var selectedPreset: SpeechPreset? {
        model.speechPresets.first { $0.id == presetID }
    }

    private var isCustom: Bool {
        presetID == "custom"
    }

    private var canSave: Bool {
        let hasKey = !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasEndpoint = !endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasModel = !modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasLabel = !label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if isCustom {
            return hasEndpoint || hasModel || hasKey || hasLabel
        }
        return hasKey || selectedPreset?.keyOptional == true || hasEndpoint || hasModel
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker(L("Service type"), selection: $presetID) {
                        Text(L("OpenAI-compatible")).tag("custom")
                        ForEach(model.speechPresets.filter { $0.id != "custom" }) { preset in
                            Text(preset.name).tag(preset.id)
                        }
                    }
                    .accessibilityIdentifier("speech.add.type")

                    if isCustom {
                        VoxtLabeledField(
                            label: L("Name"),
                            placeholder: L("e.g., Groq Whisper or Local vLLM"),
                            text: $label,
                            identifier: "speech.add.label"
                        )
                    }

                    VoxtLabeledField(
                        label: L("API address"),
                        placeholder: (selectedPreset?.endpoint?.isEmpty == false ? selectedPreset?.endpoint : nil)
                            ?? L("Address, default https://api.openai.com/v1"),
                        text: $endpoint,
                        identifier: "speech.add.endpoint"
                    )

                    VoxtLabeledField(
                        label: L("Model"),
                        placeholder: (selectedPreset?.defaultModel?.isEmpty == false ? selectedPreset?.defaultModel : nil)
                            ?? L("Model, default gpt-4o-mini-transcribe"),
                        text: $modelName,
                        identifier: "speech.add.model"
                    )

                    if let models = selectedPreset?.models, !models.isEmpty {
                        Picker(L("Suggested models"), selection: $modelName) {
                            Text(L("Default")).tag("")
                            ForEach(models, id: \.self) { Text($0).tag($0) }
                        }
                    }

                    if selectedPreset?.appID == true {
                        VoxtLabeledField(
                            label: L("App ID (optional)"),
                            placeholder: L("App ID (optional)"),
                            text: $appID
                        )
                    }
                }

                Section {
                    VoxtSecretField(
                        label: L("API key"),
                        placeholder: L("API key"),
                        text: $apiKey,
                        savedLabel: L("Saved"),
                        isSaved: false,
                        identifier: "speech.add.key"
                    )
                    if let url = selectedPreset?.keyURL.flatMap(URL.init(string:)) {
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
                } footer: {
                    Text(L("Tap Save to add and activate this service."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Add service"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Save")) {
                        model.saveNewSpeechService(
                            presetID: presetID,
                            label: label,
                            endpoint: endpoint,
                            model: modelName,
                            appID: appID,
                            apiKey: apiKey
                        )
                        VoxtHaptics.success()
                        onSaved()
                        dismiss()
                    }
                    .fontWeight(.semibold)
                    .disabled(!canSave)
                    .accessibilityIdentifier("speech.add.save")
                }
            }
            .onChange(of: presetID) { _, _ in
                endpoint = ""
                modelName = ""
                appID = ""
                if !isCustom {
                    label = ""
                }
            }
        }
    }
}

/// Scalable on-device speech model list (iOS built-in Apple Speech + ANE models).
/// Mirrors the two-tier structure of Remote saved services so future ANE models slot in cleanly.
private struct OnDeviceSpeechModelsListSection: View {
    @ObservedObject var model: AppModel
    @ObservedObject var manager: Qwen3ASRANEModelManager
    @Environment(\.voxtTheme) private var theme
    @State private var confirmHighRiskEnable = false

    private var activeLocalModel: LocalSpeechModelID {
        model.settings.speech.effectiveLocalModel
    }

    private var aneCapability: Qwen3ASRANEDeviceCapability {
        Qwen3ASRANEModelStore.deviceCapability()
    }

    private var ramGB: Double {
        Qwen3ASRANEModelStore.physicalMemoryGB()
    }

    var body: some View {
        Section {
            ForEach(LocalSpeechModelCatalog.allModels) { descriptor in
                let selected = descriptor.id == activeLocalModel
                let isUnsupported = descriptor.id == .qwen3ASR17BANE && !aneCapability.isAllowed
                Button {
                    guard !selected, !isUnsupported else { return }
                    if descriptor.id == .qwen3ASR17BANE && aneCapability.requiresHighRiskConfirmation {
                        confirmHighRiskEnable = true
                        return
                    }
                    model.selectLocalSpeechModel(descriptor.id)
                    VoxtHaptics.selection()
                } label: {
                    HStack(spacing: VoxtSpacing.sp3) {
                        Image(systemName: selected ? "checkmark" : "")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.colors.ink.color)
                            .frame(width: 16)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(title(for: descriptor.id))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Text(subtitle(for: descriptor.id))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .lineLimit(1)
                        }
                        Spacer(minLength: 8)
                        statusPill(for: descriptor.id)
                    }
                    .opacity(isUnsupported ? 0.55 : 1.0)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(isUnsupported)
                .accessibilityIdentifier("speech.local.\(descriptor.id.rawValue)")
            }
        } header: {
            VoxtSectionHeader(L("On-device models"))
                .textCase(nil)
        } footer: {
            if !aneCapability.isAllowed {
                Text(L("Qwen3-ASR 1.7B requires iOS 27+ and at least 6 GB RAM. This device is not supported, so it cannot be enabled."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
        }
        .onAppear {
            manager.refreshStatus()
        }
        .alert(L("High memory warning"), isPresented: $confirmHighRiskEnable) {
            Button(L("Cancel"), role: .cancel) {}
            Button(L("Enable anyway"), role: .destructive) {
                model.selectLocalSpeechModel(.qwen3ASR17BANE)
                VoxtHaptics.selection()
            }
        } message: {
            Text(L("Qwen3-ASR 1.7B uses ~2.2 GB of RAM while this iPhone has %.1f GB total. It may freeze your device or crash Voxt. Continue anyway?", ramGB))
        }
    }

    private func title(for id: LocalSpeechModelID) -> String {
        switch id {
        case .appleSpeech:
            return L("Apple Speech")
        case .qwen3ASR17BANE:
            return "Qwen3-ASR 1.7B"
        }
    }

    private func subtitle(for id: LocalSpeechModelID) -> String {
        switch id {
        case .appleSpeech:
            return L("Built into iOS · No download")
        case .qwen3ASR17BANE:
            return L("Apple Neural Engine · 2.14 GB · Experimental")
        }
    }

    @ViewBuilder
    private func statusPill(for id: LocalSpeechModelID) -> some View {
        let (label, isReady) = badge(for: id)
        Text(label)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(isReady ? Color.green : theme.colors.textSecondary.color)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(
                Capsule().fill(
                    isReady
                        ? Color.green.opacity(theme.isDark ? 0.16 : 0.12)
                        : (theme.isDark ? Color.white.opacity(0.10) : Color.black.opacity(0.06))
                )
            )
    }

    private func badge(for id: LocalSpeechModelID) -> (String, Bool) {
        switch id {
        case .appleSpeech:
            return (L("System"), false)
        case .qwen3ASR17BANE:
            switch aneCapability {
            case .unsupportedOS:
                return (L("Requires iOS 27+"), false)
            case .unsupportedMemory:
                return (L("Needs 6 GB+ RAM"), false)
            case .borderlineMemory, .supported:
                break
            }
            switch manager.phase {
            case .ready:
                return (L("Ready"), true)
            case .downloaded:
                return (L("Precompile"), false)
            case .downloading(let progress):
                return ("\(Int((progress.fraction * 100).rounded()))%", false)
            case .compiling:
                return (L("Compiling…"), false)
            case .notDownloaded, .failed:
                return (aneCapability.requiresHighRiskConfirmation ? L("6 GB · Risk") : L("Not downloaded"), false)
            }
        }
    }
}

/// Modal sheet for explicitly adding a new language model service (Cancel discards; Save commits).
private struct AddLanguageModelSheet: View {
    @ObservedObject var model: AppModel
    var onSaved: () -> Void
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    @State private var presetID = "custom"
    @State private var label = ""
    @State private var baseURL = ""
    @State private var modelName = ""
    @State private var apiKey = ""

    private var selectedPreset: Preset? {
        model.presets.first { $0.id == presetID }
    }

    private var isCustom: Bool {
        presetID == "custom"
    }

    private var canSave: Bool {
        let hasKey = !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasURL = !baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasModel = !modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasLabel = !label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if isCustom {
            return hasURL || hasModel || hasKey || hasLabel
        }
        return hasKey || selectedPreset?.keyOptional == true || hasURL || hasModel
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker(L("Service type"), selection: $presetID) {
                        Text(L("OpenAI-compatible")).tag("custom")
                        ForEach(model.presets.filter { $0.id != "custom" }) { preset in
                            Text(preset.name).tag(preset.id)
                        }
                    }
                    .accessibilityIdentifier("lm.add.type")

                    if isCustom {
                        VoxtLabeledField(
                            label: L("Name"),
                            placeholder: L("e.g., Local Ollama or Company Gateway"),
                            text: $label,
                            identifier: "lm.add.label"
                        )
                    }

                    VoxtLabeledField(
                        label: L("API address"),
                        placeholder: selectedPreset?.baseURL ?? L("API address, https://…/v1"),
                        text: $baseURL,
                        identifier: "lm.add.baseURL"
                    )

                    VoxtLabeledField(
                        label: L("Model"),
                        placeholder: selectedPreset?.defaultModel ?? L("Model"),
                        text: $modelName,
                        identifier: "lm.add.model"
                    )

                    if let models = selectedPreset?.models, !models.isEmpty {
                        Picker(L("Suggested models"), selection: $modelName) {
                            Text(L("Default")).tag("")
                            ForEach(models, id: \.self) { Text($0).tag($0) }
                        }
                    }
                }

                Section {
                    VoxtSecretField(
                        label: selectedPreset?.keyOptional == true ? L("API key (optional)") : L("API key"),
                        placeholder: L("API key"),
                        text: $apiKey,
                        savedLabel: L("Saved"),
                        isSaved: false,
                        identifier: "lm.add.key"
                    )
                    if let url = selectedPreset?.keyURL.flatMap(URL.init(string:)) {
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
                } footer: {
                    Text(L("Tap Save to add and activate this service."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Add service"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Save")) {
                        model.saveNewLanguageModel(
                            presetID: presetID,
                            label: label,
                            baseURL: baseURL,
                            model: modelName,
                            apiKey: apiKey
                        )
                        VoxtHaptics.success()
                        onSaved()
                        dismiss()
                    }
                    .fontWeight(.semibold)
                    .disabled(!canSave)
                    .accessibilityIdentifier("lm.add.save")
                }
            }
            .onChange(of: presetID) { _, _ in
                baseURL = ""
                modelName = ""
                if !isCustom {
                    label = ""
                }
            }
        }
    }
}

/// Experimental Qwen3-ASR-1.7B Core AI ANE model management panel.
private struct Qwen3ASRANESettingsSection: View {
    @ObservedObject var model: AppModel
    @ObservedObject var manager: Qwen3ASRANEModelManager
    let speechContextTrailingStatus: String
    let speechContextCrossLinkFooter: String
    @Environment(\.voxtTheme) private var theme
    @State private var confirmHighRiskDownload = false

    private var diskGB: Double { Qwen3ASRANEModelStore.availableDiskGB() }
    private var ramGB: Double { Qwen3ASRANEModelStore.physicalMemoryGB() }
    private var coreAISupported: Bool { Qwen3ASRANEModelStore.isCoreAISupported }
    private var capability: Qwen3ASRANEDeviceCapability { Qwen3ASRANEModelStore.deviceCapability() }
    private var hasEnoughDisk: Bool {
        diskGB <= 0 || Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: diskGB)
    }

    var body: some View {
        Section {
            VoxtSettingRow(
                title: L("Apple Core AI (ANE)"),
                value: coreAISupported ? L("Available") : L("Requires iOS 27+"),
                statusActive: coreAISupported
            )
            VoxtSettingRow(
                title: L("Device memory"),
                value: String(format: "%.1f GB RAM", ramGB)
            )
            VoxtSettingRow(
                title: L("Free storage"),
                value: String(format: "%.1f GB", diskGB)
            )
            switch capability {
            case .borderlineMemory(let ram):
                VoxtNotice(
                    tone: .warning,
                    message: L("Warning: this iPhone has %.1f GB RAM while Qwen3-ASR 1.7B uses ~2.2 GB. Running it may freeze your device or crash Voxt under memory pressure.", ram)
                )
            case .supported:
                VoxtNotice(
                    tone: .warning,
                    message: L("Experimental local model (~2.2 GB peak RAM). Heavy multitasking may still slow down your device or crash Voxt; weights auto-unload when idle or under memory pressure.")
                )
            case .unsupportedOS, .unsupportedMemory:
                VoxtNotice(
                    tone: .warning,
                    message: L("Qwen3-ASR 1.7B requires iOS 27+ and at least 6 GB RAM. This device is not supported, so it cannot be enabled.")
                )
            }
            if diskGB > 0 && !Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: diskGB) {
                VoxtNotice(
                    tone: .warning,
                    message: L("Requires at least 4.5 GB free storage to download and compile this model.")
                )
            } else if diskGB > 0 && diskGB < 18.0 {
                VoxtNotice(
                    tone: .warning,
                    message: L("Core AI may evict compiled ANE caches when free storage drops below 15 GB.")
                )
            }
        } header: {
            VoxtSectionHeader(L("Qwen3-ASR 1.7B (Experimental)"))
                .textCase(nil)
        } footer: {
            Text(L("Runs Apache-2.0 Qwen3-ASR-1.7B fully offline on Apple Neural Engine (Core ML encoder + Core AI 4-bit decoder). Works in Voice tab and background keyboard (Route A); weights auto-unload when idle, under memory pressure, or when switching engines."))
                .voxtText(.footnote)
                .foregroundStyle(theme.colors.textSecondary.color)
        }

        Section {
            Picker(L("Download source"), selection: $manager.mirror) {
                Text(verbatim: "HuggingFace").tag(Qwen3ASRANEMirror.huggingFace)
                Text(L("HF Mirror (hf-mirror)")).tag(Qwen3ASRANEMirror.hfMirror)
            }
            .disabled(isBusy)

            switch manager.phase {
            case .notDownloaded:
                Button {
                    if capability.requiresHighRiskConfirmation {
                        confirmHighRiskDownload = true
                    } else {
                        manager.startDownload()
                    }
                } label: {
                    Text(L("Download model (2.14 GB)"))
                }
                .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                .disabled(!capability.isAllowed || !hasEnoughDisk)
                .listRowInsets(EdgeInsets(top: 8, leading: 16, bottom: 8, trailing: 16))
                .accessibilityIdentifier("speech.ane.download")
                .alert(L("High memory warning"), isPresented: $confirmHighRiskDownload) {
                    Button(L("Cancel"), role: .cancel) {}
                    Button(L("Download anyway"), role: .destructive) {
                        manager.startDownload()
                    }
                } message: {
                    Text(L("Qwen3-ASR 1.7B uses ~2.2 GB of RAM while this iPhone has %.1f GB total. It may freeze your device or crash Voxt. Continue anyway?", ramGB))
                }

            case .downloading(let progress):
                VStack(alignment: .leading, spacing: 8) {
                    ProgressView(value: progress.fraction)
                    HStack {
                        Text(String(format: "%.2f / %.2f GB (%d/%d)",
                                    Double(progress.downloadedBytes) / 1_073_741_824.0,
                                    Double(progress.totalBytes) / 1_073_741_824.0,
                                    progress.completedFiles,
                                    progress.totalFiles))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        Spacer()
                        Button(L("Cancel")) {
                            manager.cancelActiveOperation()
                        }
                        .font(.system(size: 13, weight: .semibold))
                    }
                    if !progress.currentFile.isEmpty {
                        Text(progress.currentFile)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(theme.colors.textMuted.color)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .padding(.vertical, 4)

            case .downloaded:
                VStack(alignment: .leading, spacing: 10) {
                    VoxtNotice(
                        tone: .neutral,
                        message: L("Model downloaded (2.14 GB). Precompile once in foreground (~30 s) before dictating.")
                    )
                    Button {
                        manager.precompile()
                    } label: {
                        Text(L("Precompile to ANE (~30 s)"))
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .disabled(!capability.isAllowed)
                    .accessibilityIdentifier("speech.ane.compile")
                }
                .padding(.vertical, 4)

            case .compiling(let elapsed):
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 10) {
                        ProgressView().controlSize(.small)
                        Text(L("Compiling for Apple Neural Engine… (%d s)", elapsed))
                            .voxtText(.callout)
                    }
                    Text(L("Keep Voxt open on screen. Subsequent warm loads take ~0.4 s."))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                .padding(.vertical, 4)

            case .ready(let compileSeconds):
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        VoxtStatusDot(active: true)
                        if let secs = compileSeconds {
                            Text(L("Ready on ANE (compiled in %.1f s)", secs))
                                .voxtText(.callout)
                        } else {
                            Text(L("Ready on ANE"))
                                .voxtText(.callout)
                        }
                    }
                    HStack(spacing: 10) {
                        if manager.isLoadedInMemory {
                            Button(L("Unload RAM now")) {
                                manager.unloadWeightsNow()
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                        } else {
                            Button(L("Warm load (~0.4 s)")) {
                                manager.precompile()
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                        }
                        Spacer()
                        Text(manager.isLoadedInMemory ? L("Loaded in RAM") : L("Unloaded (auto-reloads on speak)"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
                .padding(.vertical, 4)

            case .failed(let message):
                VStack(alignment: .leading, spacing: 10) {
                    VoxtNotice(tone: .error, message: message)
                    Button(manager.store.isDownloaded ? L("Retry precompile") : L("Retry download")) {
                        if manager.store.isDownloaded {
                            manager.precompile()
                        } else {
                            manager.startDownload()
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                }
                .padding(.vertical, 4)
            }

            if manager.store.isDownloaded && !isBusy {
                Button(role: .destructive) {
                    manager.deleteDownloadedModel()
                } label: {
                    Text(L("Delete downloaded model"))
                }
            }
        } header: {
            VoxtSectionHeader(L("Qwen3-ASR 1.7B · Model package"))
                .textCase(nil)
        }

        if let t = manager.lastTelemetry {
            Section {
                VoxtSettingRow(title: L("TTFT / Total"), value: String(format: "%.0f ms / %.0f ms", t.ttftMs, t.totalMs))
                VoxtSettingRow(title: L("Encoder / Prefill"), value: String(format: "%.0f ms / %.0f ms", t.encoderMs, t.prefillMs))
                VoxtSettingRow(title: L("Decode speed"), value: String(format: "%.1f tok/s (%d tok)", t.decodeTokPerSec, t.decodeTokens))
                VoxtSettingRow(title: L("App footprint / Thermal"), value: String(format: "%.0f MB · %@", t.residentMB, t.thermalState))
            } header: {
                VoxtSectionHeader(L("Last ANE run"))
                    .textCase(nil)
            }
        }

        Section {
            NavigationLink {
                DictionarySettings(model: model, focusSpeechContext: true)
            } label: {
                VoxtSettingRow(
                    title: L("Speech context"),
                    value: speechContextTrailingStatus
                )
            }
            .accessibilityIdentifier("speech.contextCrossLink")
        } footer: {
            Text(speechContextCrossLinkFooter)
                .voxtText(.footnote)
                .foregroundStyle(theme.colors.textSecondary.color)
        }

        Section {
            Link(destination: URL(string: "https://github.com/luokelabs/qwen3-asr-ane")!) {
                HStack(spacing: VoxtSpacing.sp3) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: "luokelabs/qwen3-asr-ane")
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(verbatim: "github.com/luokelabs/qwen3-asr-ane")
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    Spacer(minLength: 8)
                    Text(verbatim: "Apache-2.0")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
            .accessibilityIdentifier("speech.ane.credit.github")
        } header: {
            VoxtSectionHeader(L("Acknowledgements"))
                .textCase(nil)
        }
        .onAppear {
            manager.refreshStatus()
        }
        .onChange(of: manager.phase) { _, next in
            #if os(iOS)
            if case .compiling = next {
                UIApplication.shared.isIdleTimerDisabled = true
            } else if case .downloading = next {
                UIApplication.shared.isIdleTimerDisabled = true
            } else {
                UIApplication.shared.isIdleTimerDisabled = false
            }
            #endif
        }
    }

    private var isBusy: Bool {
        switch manager.phase {
        case .downloading, .compiling:
            return true
        default:
            return false
        }
    }
}

/// Controls whether the Chinese-specific auto-spacing picker is shown in Transcribe settings.
public enum TranscribeFormattingVisibility {
    public static func shouldShowChineseSpacing(
        uiLanguage: String,
        mainLanguage: String,
        otherLanguages: [String],
        preferredLanguages: [String] = Locale.preferredLanguages,
        chineseSpacing: ChineseSpacingMode
    ) -> Bool {
        if AppLocalization.isChinese(uiLanguage, preferred: preferredLanguages) {
            return true
        }
        if mainLanguage.lowercased().hasPrefix("zh") {
            return true
        }
        if otherLanguages.contains(where: { $0.lowercased().hasPrefix("zh") }) {
            return true
        }
        return chineseSpacing != .latin
    }
}

struct FeatureSettingsView: View {
    var title: String
    @Binding var feature: AppSettings.FeatureSettings
    var structure: Bool
    var showFormatting: Bool = false
    var showChineseSpacing: Bool = false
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
            if showFormatting {
                Section {
                    Toggle(L("Omit trailing period"), isOn: $feature.omitTrailingPeriod)
                    if showChineseSpacing {
                        Picker(L("Auto-space English & numbers"), selection: $feature.chineseSpacing) {
                            Text(L("Off")).tag(ChineseSpacingMode.off)
                            Text(L("English only")).tag(ChineseSpacingMode.latin)
                            Text(L("English & numbers")).tag(ChineseSpacingMode.latinAndDigits)
                        }
                        .pickerStyle(.menu)
                    }
                } header: {
                    VoxtSectionHeader(L("Formatting"))
                        .textCase(nil)
                } footer: {
                    Text(L("Applied after cleanup; also applies when Clean up speech is off."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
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

struct LanguagePickerList: View {
    @ObservedObject var model: AppModel
    var title: String
    @Binding var code: String
    var automatic: Bool
    var showDoneButton: Bool = false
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
        #if os(iOS)
        .searchable(text: $search, placement: .navigationBarDrawer(displayMode: .always), prompt: L("Search languages"))
        #else
        .searchable(text: $search, prompt: L("Search languages"))
        #endif
        .navigationTitle(title)
        .toolbar {
            if showDoneButton {
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Done")) {
                        dismiss()
                    }
                    .fontWeight(.semibold)
                }
            }
        }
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
        #if os(iOS)
        .searchable(text: $search, placement: .navigationBarDrawer(displayMode: .always), prompt: L("Search languages"))
        #else
        .searchable(text: $search, prompt: L("Search languages"))
        #endif
        .navigationTitle(L("Other languages I speak"))
    }
}
