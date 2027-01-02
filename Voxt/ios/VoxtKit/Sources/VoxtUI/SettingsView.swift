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
    @State private var versionTapCount = 0
    @State private var lastVersionTap = Date.distantPast
    @State private var developerUnlockedNotice = false
    @State private var showingSpeechPicker = false
    @State private var showingLanguagePicker = false
    @Environment(\.voxtTheme) private var theme

    private var query: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    internal static func matches(query: String, _ terms: [String]) -> Bool {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return true }
        return terms.contains { $0.localizedCaseInsensitiveContains(trimmed) }
    }

    internal static func showsDeveloperRow(query: String) -> Bool {
        matches(query: query, [L("Developer options"), "developer", "debug", "prompt", "开发者"])
    }

    internal static func showsDiagnosticsRow(query: String) -> Bool {
        matches(query: query, [L("Diagnostics"), "diagnostics", "debug", "log", "export", "zip", "telemetry", "performance", "latency", "battery", "诊断", "日志", "导出", "遥测", "性能", "时延", "电量"])
    }

    private func matches(_ terms: String...) -> Bool {
        Self.matches(query: query, terms)
    }

    private var showCaptureSection: Bool {
        matches(L("Voxt keyboard"), L("Speak in any app"), L("Keyboard"))
            || matches(L("Siri & Shortcuts"), "siri", "shortcuts", "action button", "control center", "spotlight", "intents", "onboarding", "guide", "快捷指令", "操作按钮", "控制中心", "引导", "系统")
            || matches(L("Writing"), L("Transcribe"), L("Translate"), L("Rewrite"), transcribeSummary)
            || matches(L("Languages"), L("App language"), L("Main language"), L("Other languages I speak"))
            || matches(L("Vocabulary"), L("Dictionary"), L("Snippets"), L("Terms"), L("Speech context"), L("Cleanup rules"))
    }

    internal static func showsAISection(query: String) -> Bool {
        matches(query: query, [L("Providers"), L("Apple Speech"), L("On-Device ANE"), L("On-device"), "openai", "chatgpt", "provider", "api", "key", "ane", "提供方", "本机", "登录"])
            || matches(query: query, [L("Speech models"), "asr", "whisper", "soniox", "语音"])
            || matches(query: query, [L("Language models"), "llm", "cleanup", "语言", "润色"])
    }

    private var showAISection: Bool {
        Self.showsAISection(query: query)
            || matches(model.speechDisplayName, model.speechModelShortValue, llmShortValue)
    }

    private var showIntegrationsSection: Bool {
        matches(L("Connected apps"), L("Notion"), L("Feishu"), "lark", "linear", "mcp", "connector", "连接", "应用", "飞书")
            || matches(L("Sync"), L("iCloud sync"), L("Import settings…"), L("Export settings…"), L("Reset all data…"), "icloud", "sync", "backup", "mac", "library", "reset", "同步", "备份", "重置")
            || matches(L("Organization & MDM"), "mdm", "organization", "enterprise", "profile", "provision", "组织", "企业", "配置下发", "托管")
    }

    private var showDeveloperRow: Bool {
        Self.showsDeveloperRow(query: query)
    }

    private var showDiagnosticsRow: Bool {
        Self.showsDiagnosticsRow(query: query)
    }

    private var showDeveloperSection: Bool {
        showDeveloperRow || showDiagnosticsRow
    }

    private var showAboutSection: Bool {
        matches(
            L("Check for updates"), L("Open source licenses"), L("Version"),
            "update", "testflight", "license", "open source", "version",
            "acknowledgements", "trademark", "brand", "logo",
            "更新", "检查更新", "开源", "协议", "致谢", "商标", "品牌", "版权", "版本"
        )
    }

    private var hasAnyMatch: Bool {
        showCaptureSection || showAISection || showIntegrationsSection || showDeveloperSection || showAboutSection
    }

    var body: some View {
        Form {
            if !hasAnyMatch {
                Section {
                    VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching settings."))
                        .listRowBackground(Color.clear)
                }
            }

            if AppModel.isUILabPinnedInInfoPlist && (query.isEmpty || matches(L("UI Lab"), "ui lab", "lab", "track 2", "实验", "预览")) {
                Section {
                    NavigationLink {
                        UILabView(model: model)
                    } label: {
                        VoxtSettingRow(
                            symbol: "slider.horizontal.3",
                            title: L("UI Lab"),
                            value: model.uiLab.isAnyExperimentActive ? L("Active") : L("Original")
                        )
                    }
                    .accessibilityIdentifier("settings.uiLab")
                } header: {
                    VoxtSectionHeader(L("Private testing"))
                        .textCase(nil)
                }
            }

            // Group 1: Capture & Writing (4 rows)
            if showCaptureSection {
                Section {
                    if matches(L("Voxt keyboard"), L("Speak in any app"), L("Keyboard")) {
                        NavigationLink {
                            KeyboardSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Voxt keyboard"),
                                value: model.keyboardSettingsStatusLabel
                            )
                        }
                        .accessibilityIdentifier("settings.keyboard")
                    }

                    if matches(L("Siri & Shortcuts"), "siri", "shortcuts", "action button", "control center", "spotlight", "intents", "onboarding", "guide", "快捷指令", "操作按钮", "控制中心", "引导", "系统") {
                        NavigationLink {
                            SystemShortcutsGuideView(model: model)
                        } label: {
                            VoxtSettingRow(title: L("Siri & Shortcuts"))
                        }
                        .accessibilityIdentifier("settings.systemShortcuts")
                    }

                    if matches(L("Writing"), L("Transcribe"), L("Translate"), L("Rewrite"), transcribeSummary) {
                        NavigationLink {
                            WritingStyleSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Writing"),
                                value: transcribeSummary
                            )
                        }
                        .accessibilityIdentifier("settings.writingStyle")
                    }

                    if matches(L("Languages"), L("App language"), L("Main language"), L("Other languages I speak")) {
                        NavigationLink {
                            LanguagesSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Languages"),
                                value: model.languageName(model.settings.mainLanguage())
                            )
                        }
                        .accessibilityIdentifier("settings.languages")
                    }

                    if matches(L("Vocabulary"), L("Dictionary"), L("Snippets"), L("Terms"), L("Speech context"), L("Cleanup rules")) {
                        NavigationLink {
                            DictionaryAndSnippetsSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Vocabulary"),
                                value: dictionarySummary
                            )
                        }
                        .accessibilityIdentifier("settings.dictionary")
                    }
                } header: {
                    VoxtSectionHeader(L("General"))
                        .textCase(nil)
                }
            }

            // Group 2: Models (Provider-first: configure Providers, then pick Speech & Language models directly)
            if showAISection {
                Section {
                    if matches(L("Providers"), L("Apple Speech"), L("On-Device ANE"), "openai", "chatgpt", "provider", "api", "key", "ane", "提供方", "本机", "登录") {
                        NavigationLink {
                            ProvidersHubView(model: model)
                        } label: {
                            let total = 1 + (model.isLocalANEProviderActive ? 1 : 0) + model.configuredProviderAccountsCount
                            VoxtSettingRow(
                                title: L("Providers"),
                                subtitle: query.isEmpty ? nil : L("Models / Providers"),
                                value: total == 1 ? L("1 provider") : L("%d providers", total)
                            )
                        }
                        .accessibilityIdentifier("settings.providers")
                    }

                    if matches(L("Speech models"), model.speechDisplayName, model.speechModelShortValue, "asr", "whisper", "soniox", "语音") {
                        let locked = model.isScopeLocked(.speechModel)
                        Button {
                            VoxtHaptics.selection()
                            showingSpeechPicker = true
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                VoxtSettingRow(
                                    title: L("Speech models"),
                                    subtitle: query.isEmpty ? nil : L("Models / Speech recognition"),
                                    value: model.speechModelShortValue
                                )
                                Image(systemName: locked ? "lock.fill" : "chevron.up.chevron.down")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(locked)
                        .accessibilityIdentifier("settings.speechModels")
                    }

                    if matches(L("Language models"), llmShortValue, "llm", "cleanup", "语言", "润色") {
                        let locked = model.isScopeLocked(.languageModel)
                        Button {
                            VoxtHaptics.selection()
                            showingLanguagePicker = true
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                VoxtSettingRow(
                                    title: L("Language models"),
                                    subtitle: query.isEmpty ? nil : L("Models / Language cleanup"),
                                    value: llmShortValue
                                )
                                Image(systemName: locked ? "lock.fill" : "chevron.up.chevron.down")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(locked)
                        .accessibilityIdentifier("settings.languageModels")
                    }
                } header: {
                    VoxtSectionHeader(L("Models"))
                        .textCase(nil)
                } footer: {
                    if (model.isScopeLocked(.providers) || model.isScopeLocked(.speechModel) || model.isScopeLocked(.languageModel)),
                       let notice = model.managedOrganizationNotice {
                        Text(notice)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }

            // Group 3: Data (2 rows)
            if showIntegrationsSection {
                Section {
                    if matches(L("Connected apps"), L("Notion"), L("Feishu"), "lark", "linear", "mcp", "connector", "连接", "应用", "飞书") {
                        NavigationLink {
                            ConnectorsView(model: model)
                        } label: {
                            let count = model.connectedConnectors.count
                            VoxtSettingRow(
                                title: L("Connected apps"),
                                value: count > 0 ? L("%d connected", count) : nil
                            )
                        }
                        .accessibilityIdentifier("settings.connectedApps")
                    }

                    if matches(L("Sync"), L("iCloud sync"), L("Import settings…"), L("Export settings…"), L("Reset all data…"), "icloud", "sync", "backup", "mac", "library", "reset", "同步", "备份", "重置") {
                        NavigationLink {
                            SyncAndBackupSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Sync"),
                                value: model.iCloudSyncEnabled ? L("iCloud") : L("Local")
                            )
                        }
                        .accessibilityIdentifier("settings.syncBackup")
                    }

                    if matches(L("Organization & MDM"), "mdm", "organization", "enterprise", "profile", "provision", "组织", "企业", "配置下发", "托管") {
                        NavigationLink {
                            OrganizationMDMView(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Organization & MDM"),
                                value: model.activeManagedPolicy.isManaged
                                    ? (model.activeManagedOrganization ?? L("Managed"))
                                    : L("Personal")
                            )
                        }
                        .accessibilityIdentifier("settings.organizationMDM")
                    }
                } header: {
                    VoxtSectionHeader(L("Data"))
                        .textCase(nil)
                }
            }

            // Group 4: About (updates, licenses, version, Developer options, Diagnostics)
            if showAboutSection || showDeveloperSection {
                Section {
                    if showAboutSection {
                        if AppReleasePolicy.allowsExternalUpdateFeed && (query.isEmpty || matches(L("Check for updates"), "update", "testflight", "更新", "检查更新", "版本")) {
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
                                                VoxtBadge(L("Build %d available", release.latestBuild))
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

                        if query.isEmpty || matches(L("Open source licenses"), "license", "open source", "acknowledgements", "trademark", "brand", "logo", "开源", "协议", "致谢", "商标", "品牌", "版权") {
                            NavigationLink {
                                OpenSourceLicensesView()
                            } label: {
                                VoxtSettingRow(title: L("Open source licenses"))
                            }
                            .accessibilityIdentifier("settings.openSourceLicenses")
                        }

                        if query.isEmpty || matches(L("Version"), "version", "版本") {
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
                    }

                    if showDeveloperRow {
                        NavigationLink {
                            DeveloperSettings(model: model)
                        } label: {
                            VoxtSettingRow(title: L("Developer options"))
                        }
                        .accessibilityIdentifier("settings.developer")
                    }

                    if showDiagnosticsRow {
                        NavigationLink {
                            DiagnosticsSettings(model: model)
                        } label: {
                            VoxtSettingRow(
                                title: L("Diagnostics"),
                                value: !model.settings.diagnostics.enabled
                                    ? L("Off")
                                    : (model.settings.diagnostics.hasSensitiveCapture ? L("Extended") : L("Standard"))
                            )
                        }
                        .accessibilityIdentifier("settings.diagnostics")
                    }
                } header: {
                    VoxtSectionHeader(L("About"))
                        .textCase(nil)
                } footer: {
                    if query.isEmpty {
                        Text(L("On-device models run offline. Remote services receive only the audio or text you route to them; API keys live in Apple Keychain."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }

            if query.isEmpty && model.settings.developer.enabled {
                #if DEBUG
                Section {
                    NavigationLink {
                        UILabView(model: model)
                    } label: {
                        VoxtSettingRow(
                            symbol: "slider.horizontal.3",
                            title: L("UI Lab"),
                            value: model.uiLab.isAnyExperimentActive ? L("Active") : L("Original")
                        )
                    }
                    NavigationLink {
                        VoxtDesignCatalogView()
                    } label: {
                        VoxtSettingRow(title: "VoxtDesign", value: "Catalog")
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
        .navigationDestination(isPresented: $model.openLocalModelsRequested) {
            LocalANEModelsView(model: model)
        }
        .navigationDestination(isPresented: $model.openConnectorsRequested) {
            ConnectorsView(model: model)
        }
        .navigationDestination(isPresented: $model.openSystemShortcutsRequested) {
            SystemShortcutsGuideView(model: model)
        }
        .sheet(isPresented: $showingSpeechPicker) {
            ActiveSpeechPickerSheet(model: model)
                .voxtThemed()
        }
        .sheet(isPresented: $showingLanguagePicker) {
            ActiveLanguagePickerSheet(model: model)
                .voxtThemed()
        }
    }

    private var llmShortValue: String {
        if !model.settings.transcribe.cleanup { return L("Off") }
        return model.pipelineLanguageName(.transcribe)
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

        #if DEBUG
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
        #endif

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
                VoxtSectionHeader(L("Pipeline"))
                    .textCase(nil)
            }

            Section {
                Toggle(isOn: $showHistoryTimings) {
                    VoxtSettingRow(
                        title: L("Show timings in History")
                    )
                }
            } header: {
                VoxtSectionHeader(L("History"))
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
                .disabled(model.isScopeLocked(.prompts))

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
                .disabled(model.isScopeLocked(.prompts))
            } header: {
                VoxtSectionHeader(L("Built-in system prompts"))
                    .textCase(nil)
            } footer: {
                if model.isScopeLocked(.prompts), let notice = model.managedOrganizationNotice {
                    Text(notice)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    Text(L("Shared with desktop Voxt. Filling this replaces the built-in instructions completely; leave empty to restore default."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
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
                .disabled(model.isScopeLocked(.prompts))
                .accessibilityIdentifier("developer.reset")
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Developer options"))
        .hideTabBarOnPush()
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
                Toggle(L("Local diagnostics & performance"), isOn: $model.settings.diagnostics.enabled)
                    .accessibilityIdentifier("diagnostics.enabled")
            } footer: {
                Text(L("Records timings, error codes, memory, and battery impact locally (< 3 MB, 7-day window)—never your text, prompts, or audio unless opted in."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            if model.settings.diagnostics.enabled {
                Section {
                    NavigationLink {
                        DeveloperTelemetryView(model: model)
                    } label: {
                        VoxtSettingRow(
                            title: L("On-device performance"),
                            subtitle: L("Latency, error rates, memory, and battery impact")
                        )
                    }
                    .accessibilityIdentifier("diagnostics.telemetry")
                }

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
                        Text(L("Clear diagnostics data"))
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
        .navigationTitle(L("Diagnostics"))
        .hideTabBarOnPush()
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

/// Dedicated provider detail screen for iOS built-in Apple Speech (`Settings → Providers → Apple Speech`).
/// Strictly scoped to Apple Speech with zero third-party open-weight models mixed in.
struct AppleSpeechProviderDetailView: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    private var speechLocked: Bool { model.isScopeLocked(.speechModel) }

    var body: some View {
        Form {
            Section {
                HStack(spacing: VoxtSpacing.sp3) {
                    VoxtIconBadge("waveform", size: 36, cornerRadius: 9, bordered: true)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(L("Apple Speech"))
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(L("Speech only, built-in"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    Spacer()
                }
                .padding(.vertical, 2)

                Toggle(L("Only on this iPhone"), isOn: $model.settings.speech.requireOffline)
                    .disabled(speechLocked)
            } footer: {
                Text(L("Uses Apple's built-in speech recognition. Offline-only blocks cloud fallback."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Apple Speech"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}

/// Peer runtime provider detail screen (`Settings → Providers → On-Device ANE`).
/// Mirrors `ProviderAccountDetailView` structure so local runtimes and cloud providers stay symmetric.
struct LocalANEProviderDetailView: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme
    @State private var confirmRemove = false

    private var providersLocked: Bool { model.isScopeLocked(.providers) }
    private var installedCount: Int { model.installedLocalANEModelCount }

    private var countLabel: String {
        if installedCount == 0 { return L("Not installed") }
        return installedCount == 1 ? L("1 model") : L("%d models", installedCount)
    }

    var body: some View {
        Form {
            Section {
                HStack(spacing: VoxtSpacing.sp3) {
                    VoxtIconBadge("cpu", size: 36, cornerRadius: 9, bordered: true)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(L("On-Device ANE"))
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(LocalEngines.available ? L("Speech & Language, on-device") : L("Speech only, on-device"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    Spacer()
                }
                .padding(.vertical, 2)
            }

            Section {
                NavigationLink {
                    LocalANEModelsView(model: model)
                } label: {
                    VoxtSettingRow(
                        title: L("Manage models"),
                        subtitle: L("Download and manage tested ANE models"),
                        value: countLabel
                    )
                }
                .accessibilityIdentifier("localANE.manageModels")
            } header: {
                VoxtSectionHeader(L("Models"))
                    .textCase(nil)
            }

            Section {
                NavigationLink {
                    OnDeviceAdvancedDiagnosticsView(model: model, manager: model.aneModelManager)
                } label: {
                    VoxtSettingRow(
                        title: L("Advanced & diagnostics"),
                        subtitle: L("Memory mode, download source, and run history")
                    )
                }
                .accessibilityIdentifier("onDevice.advanced")
            } header: {
                VoxtSectionHeader(L("More"))
                    .textCase(nil)
            } footer: {
                Text(L("Experimental: On-Device ANE uses higher memory and battery and may warm up your iPhone. Qwen3.5-0.8B performs single-line cleanup only and ignores custom rules; Qwen3-4B follows custom instructions. Installed models appear automatically in your Speech and Language pickers."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            if !providersLocked {
                Section {
                    Button(L("Remove provider"), role: .destructive) {
                        if installedCount > 0 {
                            confirmRemove = true
                        } else {
                            model.removeLocalANEProvider()
                            dismiss()
                        }
                    }
                    .accessibilityIdentifier("localANE.remove")
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("On-Device ANE"))
        .inlineTitle()
        .hideTabBarOnPush()
        .confirmationDialog(
            L("Remove On-Device ANE?"),
            isPresented: $confirmRemove,
            titleVisibility: .visible
        ) {
            Button(L("Remove provider"), role: .destructive) {
                model.removeLocalANEProvider()
                dismiss()
            }
            Button(L("Cancel"), role: .cancel) {}
        } message: {
            Text(L("Downloaded weights will be removed from this iPhone. You can add On-Device ANE again anytime."))
        }
    }
}

/// Curated, searchable model library for the peer `On-Device ANE` provider (`Manage models`).
/// Mirrors `ProviderModelCatalogView` filter pills and separates tested third-party open models clearly.
struct LocalANEModelsView: View {
    @ObservedObject var model: AppModel
    @ObservedObject private var aneManager: Qwen3ASRANEModelManager
    @Environment(\.voxtTheme) private var theme
    @State private var search = ""
    @State private var filter: CatalogFilter = .all
    @State private var confirmHighRiskDownload = false
    @State private var blockedActionAlert: BlockedActionAlert?

    private struct BlockedActionAlert: Identifiable {
        let id = UUID()
        let title: String
        let message: String
    }

    private func lockedAlert() -> BlockedActionAlert {
        BlockedActionAlert(
            title: L("Managed by your organization"),
            message: L("This setting is managed by your organization and cannot be changed.")
        )
    }

    private func prepareBlockedAlert(for modelName: String, locked: Bool, unsupportedReason: String? = nil) -> BlockedActionAlert? {
        if locked { return lockedAlert() }
        if let unsupportedReason {
            return BlockedActionAlert(title: L("Model unavailable"), message: unsupportedReason)
        }
        if let reason = model.localPrepareBlockedReason(for: modelName) {
            return BlockedActionAlert(title: L("Another model is preparing"), message: reason)
        }
        return nil
    }

    private func downloadBlockedAlert(for modelName: String, parts: [String]?, locked: Bool, unsupportedReason: String? = nil) -> BlockedActionAlert? {
        if locked { return lockedAlert() }
        if let unsupportedReason {
            return BlockedActionAlert(title: L("Model unavailable"), message: unsupportedReason)
        }
        if let reason = model.localDownloadBlockedReason(for: modelName, parts: parts) {
            return BlockedActionAlert(title: L("Another download is in progress"), message: reason)
        }
        return nil
    }

    private enum CatalogFilter: String, CaseIterable {
        case all
        case installed
        case speech
        case language
    }

    private enum ModelItem: Identifiable {
        case qwen06B
        case qwen17B
        case qwen35_08B
        case qwen3_4B

        var id: String {
            switch self {
            case .qwen06B: return "qwen3-asr-0.6b"
            case .qwen17B: return "qwen3-asr-1.7b"
            case .qwen35_08B: return "qwen3.5-0.8b"
            case .qwen3_4B: return "qwen3-4b"
            }
        }

        var name: String {
            switch self {
            case .qwen06B: return LocalRecognitionChoice.qwen3_06B.name
            case .qwen17B: return LocalRecognitionChoice.qwen3_17B.name
            case .qwen35_08B: return LocalCleanupChoice.qwen35_08B.name
            case .qwen3_4B: return LocalCleanupChoice.qwen3_4B.name
            }
        }

        var isSpeech: Bool {
            switch self {
            case .qwen06B, .qwen17B: return true
            case .qwen35_08B, .qwen3_4B: return false
            }
        }
    }

    init(model: AppModel) {
        self.model = model
        _aneManager = ObservedObject(wrappedValue: model.aneModelManager)
    }

    private var speechLocked: Bool { model.isScopeLocked(.speechModel) }
    private var languageLocked: Bool { model.isScopeLocked(.languageModel) }
    private var capability: Qwen3ASRANEDeviceCapability { Qwen3ASRANEModelStore.deviceCapability() }
    private var diskGB: Double { Qwen3ASRANEModelStore.availableDiskGB() }
    private var ramGB: Double { Qwen3ASRANEModelStore.physicalMemoryGB() }
    private var hasEnoughDisk: Bool {
        diskGB <= 0 || Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: diskGB)
    }

    private var allItems: [ModelItem] {
        var list: [ModelItem] = []
        if LocalEngines.available { list.append(.qwen06B) }
        list.append(.qwen17B)
        if LocalEngines.available {
            list.append(.qwen35_08B)
            list.append(.qwen3_4B)
        }
        return list
    }

    private func isInstalled(_ item: ModelItem) -> Bool {
        switch item {
        case .qwen06B: return model.isLocal06BInstalled
        case .qwen17B: return model.isLocal17BInstalled
        case .qwen35_08B: return model.isLocalCleanupModelInstalled(.qwen35_08B)
        case .qwen3_4B: return model.isLocalCleanupModelInstalled(.qwen3_4B)
        }
    }

    private var filteredItems: [ModelItem] {
        let q = search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return allItems.filter { item in
            switch filter {
            case .all: break
            case .installed: if !isInstalled(item) { return false }
            case .speech: if !item.isSpeech { return false }
            case .language: if item.isSpeech { return false }
            }
            guard !q.isEmpty else { return true }
            return item.name.lowercased().contains(q)
                || item.id.lowercased().contains(q)
                || (item.isSpeech ? "speech recognition 语音" : "language cleanup 语言 整理").contains(q)
        }
    }

    private var dualModelActive: Bool { model.settings.speech.hasLocalCleanupActive }

    private var idleTimeoutLabel: String {
        let sec = Int(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(
            physicalMemoryGB: Qwen3ASRANEModelStore.physicalMemoryGB()
        ).rounded())
        if sec >= 60 {
            return L("%d min", sec / 60)
        }
        return L("%d s", sec)
    }

    private func isActiveModel(_ item: ModelItem) -> Bool {
        let s = model.settings.speech
        switch item {
        case .qwen06B:
            return s.engine == .local && s.localRecognition == .qwen3_06B
        case .qwen17B:
            return (s.engine == .local && s.localRecognition == .qwen3_17B)
                || (s.engine != .remote && s.effectiveLocalModel == .qwen3ASR17BANE)
        case .qwen35_08B:
            return s.hasLocalCleanupActive && s.localCleanupModel == .qwen35_08B
        case .qwen3_4B:
            return s.hasLocalCleanupActive && s.localCleanupModel == .qwen3_4B
        }
    }

    var body: some View {
        let items = filteredItems
        let speechItems = items.filter(\.isSpeech)
        let languageItems = items.filter { !$0.isSpeech }
        let showSplitSections = filter == .all || filter == .installed

        Form {
            Section {
                filterBar
                    .listRowInsets(EdgeInsets(top: 4, leading: 12, bottom: 4, trailing: 12))
                    .listRowBackground(Color.clear)
            }

            if search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Section {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Text(L("Offline privacy and local testing"))
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(theme.colors.textPrimary.color)
                            VoxtBadge(L("Experimental"))
                            Spacer(minLength: 0)
                        }
                        Text(L("iOS limits keyboard memory, so on-device speech uses the main app's background mic and closes automatically when idle. Adjust standby time in Settings → Keyboard."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.vertical, 2)
                }
            }

            if items.isEmpty {
                Section {
                    Text(L("No matching models."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                } header: {
                    VoxtSectionHeader(L("Tested"))
                        .textCase(nil)
                } footer: {
                    Text(L("Third-party open models tested with Voxt, downloaded directly from Hugging Face."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            } else if showSplitSections {
                if !speechItems.isEmpty {
                    Section {
                        ForEach(speechItems) { item in
                            modelRow(item)
                        }
                    } header: {
                        VoxtSectionHeader(L("Speech recognition (ASR)"))
                            .textCase(nil)
                    } footer: {
                        if languageItems.isEmpty {
                            Text(L("Third-party open models tested with Voxt, downloaded directly from Hugging Face."))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }

                if !languageItems.isEmpty {
                    Section {
                        ForEach(languageItems) { item in
                            modelRow(item)
                        }
                    } header: {
                        VoxtSectionHeader(L("Language cleanup (LLM)"))
                            .textCase(nil)
                    } footer: {
                        Text(L("Third-party open models tested with Voxt, downloaded directly from Hugging Face."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            } else {
                Section {
                    ForEach(items) { item in
                        modelRow(item)
                    }
                } header: {
                    VoxtSectionHeader(L("Tested"))
                        .textCase(nil)
                } footer: {
                    Text(L("Third-party open models tested with Voxt, downloaded directly from Hugging Face."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if LocalEngines.available && search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                memoryStrategySection
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: Text(L("Search models…")))
        .navigationTitle(L("Manage models"))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear {
            aneManager.refreshStatus()
        }
        .alert(L("High memory warning"), isPresented: $confirmHighRiskDownload) {
            Button(L("Cancel"), role: .cancel) {}
            Button(L("Download anyway"), role: .destructive) {
                model.downloadLocalSpeechModel(.qwen3_17B)
            }
        } message: {
            Text(L("Qwen3-ASR 1.7B may freeze your device or crash Voxt on %.1f GB devices. Continue anyway?", ramGB))
        }
        .alert(item: $blockedActionAlert) { alert in
            Alert(
                title: Text(alert.title),
                message: Text(alert.message),
                dismissButton: .default(Text(L("OK")))
            )
        }
    }

    private var filterBar: some View {
        let installedCount = allItems.filter { isInstalled($0) }.count
        let choices: [CatalogFilter] = LocalEngines.available
            ? [.all, .installed, .speech, .language]
            : [.all, .installed]
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: VoxtSpacing.sp2) {
                ForEach(choices, id: \.self) { item in
                    let active = filter == item
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { filter = item }
                    } label: {
                        Text(filterLabel(item, installedCount: installedCount))
                            .font(.system(size: 12.5, weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(active ? theme.colors.ink.color : theme.colors.control.color))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func filterLabel(_ item: CatalogFilter, installedCount: Int) -> String {
        switch item {
        case .all: return L("All")
        case .installed: return "\(L("Installed")) (\(installedCount))"
        case .speech: return L("Speech")
        case .language: return L("Language")
        }
    }

    private var memoryStrategySection: some View {
        let dual = dualModelActive
        let modes = model.settings.speech.availableMemoryModes
        let selected = model.settings.speech.memoryMode
        let locked = model.isScopeLocked(.speechModel)
        let title = dual ? L("Memory strategy (2 models)") : L("Memory strategy (1 model)")
        return Section {
            ForEach(modes, id: \.self) { mode in
                let isSelected = selected == mode
                Button {
                    guard !locked else {
                        blockedActionAlert = lockedAlert()
                        return
                    }
                    VoxtHaptics.selection()
                    model.settings.speech.localMemory = mode
                    model.saveNow()
                } label: {
                    HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                        Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(isSelected ? theme.colors.ink.color : theme.colors.textMuted.color)
                            .padding(.top, 1)
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(LocalModelStatus.name(mode, dualModel: dual))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                if dual && mode == model.settings.speech.recommendedMemory {
                                    VoxtBadge(L("Recommended"))
                                }
                            }
                            Text(LocalModelStatus.detail(mode, dualModel: dual, idleMinutesText: idleTimeoutLabel))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                    }
                    .contentShape(Rectangle())
                    .padding(.vertical, 2)
                }
                .buttonStyle(.plain)
                .opacity(locked ? 0.55 : 1.0)
                .accessibilityIdentifier("localModels.memory.\(mode.rawValue)")
            }
        } header: {
            VoxtSectionHeader(title)
                .textCase(nil)
        } footer: {
            Text(
                dual
                    ? L("Devices with tighter memory or 1.7B + 4B work best on the middle option so both models do not stay resident at once.")
                    : L("Only on-device speech recognition is enabled, so options apply to that single model.")
            )
            .voxtText(.footnote)
            .foregroundStyle(theme.colors.textSecondary.color)
        }
    }

    @ViewBuilder
    private func modelRow(_ item: ModelItem) -> some View {
        let activeBadge: String? = isActiveModel(item) ? L("Active") : nil
        switch item {
        case .qwen06B:
            localPackageRow(
                parts: [ModelCatalog.firstPart],
                title: LocalRecognitionChoice.qwen3_06B.name,
                badge: activeBadge ?? L("Fast"),
                benefit: L("Everyday dictation"),
                bytes: LocalRecognitionChoice.qwen3_06B.facts.downloadBytes,
                installed: model.isLocal06BInstalled,
                runtimeState: model.localSpeechRuntimeState(.qwen3_06B),
                locked: speechLocked,
                unsupportedReason: nil,
                onDownload: { model.downloadLocalSpeechModel(.qwen3_06B) },
                onLoad: { model.loadLocalSpeechModelIntoRAM(.qwen3_06B) },
                onUnload: { model.unloadLocalSpeechModelFromRAM(.qwen3_06B) }
            )
        case .qwen17B:
            qwen17BRow
        case .qwen35_08B:
            localPackageRow(
                parts: LocalCleanupChoice.qwen35_08B.parts,
                title: LocalCleanupChoice.qwen35_08B.name,
                badge: activeBadge ?? L("Fast"),
                benefit: L("Single-line cleanup (ignores custom rules)"),
                bytes: LocalCleanupChoice.qwen35_08B.facts.downloadBytes,
                installed: model.isLocalCleanupModelInstalled(.qwen35_08B),
                runtimeState: model.localCleanupRuntimeState(.qwen35_08B),
                locked: languageLocked,
                unsupportedReason: LocalCleanupChoice.qwen35_08B.runs() ? nil : L("This iPhone does not have enough memory to run %@.", LocalCleanupChoice.qwen35_08B.name),
                onDownload: { model.downloadLocalCleanupModel(.qwen35_08B) },
                onLoad: { model.loadLocalCleanupModelIntoRAM(.qwen35_08B) },
                onUnload: { model.unloadLocalCleanupModelFromRAM(.qwen35_08B) }
            )
        case .qwen3_4B:
            localPackageRow(
                parts: LocalCleanupChoice.qwen3_4B.parts,
                title: LocalCleanupChoice.qwen3_4B.name,
                badge: activeBadge ?? L("Most thorough"),
                benefit: L("Follows custom rules and corrections"),
                bytes: LocalCleanupChoice.qwen3_4B.facts.downloadBytes,
                installed: model.isLocalCleanupModelInstalled(.qwen3_4B),
                runtimeState: model.localCleanupRuntimeState(.qwen3_4B),
                locked: languageLocked,
                unsupportedReason: LocalCleanupChoice.qwen3_4B.runs() ? nil : L("This iPhone does not have enough memory to run %@.", LocalCleanupChoice.qwen3_4B.name),
                onDownload: { model.downloadLocalCleanupModel(.qwen3_4B) },
                onLoad: { model.loadLocalCleanupModelIntoRAM(.qwen3_4B) },
                onUnload: { model.unloadLocalCleanupModelFromRAM(.qwen3_4B) }
            )
        }
    }

    @ViewBuilder
    private var qwen17BRow: some View {
        let name = LocalRecognitionChoice.qwen3_17B.name
        let sizeText = AppModel.decimalSize(Qwen3ASRANEModelStore.totalBytes)
        let unsupportedMemory = capability.isAllowed ? nil : L("This iPhone does not have enough memory to run %@.", name)
        let unsupportedDownload = unsupportedMemory ?? (hasEnoughDisk ? nil : L("Not enough free storage to download %@.", name))
        switch aneManager.phase {
        case .notDownloaded:
            let blocked = downloadBlockedAlert(for: name, parts: nil, locked: speechLocked, unsupportedReason: unsupportedDownload)
            LocalModelRow(
                title: name,
                badge: L("Most accurate"),
                subtitle: "\(L("For important text")), \(sizeText)",
                actionTitle: capability.isAllowed ? L("Download") : L("Unavailable"),
                actionProminent: false,
                actionMuted: blocked != nil,
                onAction: {
                    if let blocked {
                        blockedActionAlert = blocked
                    } else if capability.requiresHighRiskConfirmation {
                        confirmHighRiskDownload = true
                    } else {
                        model.downloadLocalSpeechModel(.qwen3_17B)
                    }
                }
            )
            .accessibilityIdentifier("speech.ane.download")

        case .downloading(let state):
            let frac = Double(state.bytesDone) / Double(max(state.bytesTotal, 1))
            LocalModelRow(
                title: name,
                badge: L("Most accurate"),
                subtitle: L("%@ of %@", AppModel.decimalSize(state.bytesDone), AppModel.decimalSize(state.bytesTotal)),
                progress: frac,
                onCancel: { aneManager.cancelActiveOperation() }
            )

        case .downloaded:
            let blocked = prepareBlockedAlert(for: name, locked: speechLocked, unsupportedReason: unsupportedMemory)
            LocalModelRow(
                title: name,
                badge: L("Most accurate"),
                subtitle: L("Not compiled, not in RAM, %@", sizeText),
                actionTitle: L("Compile & load"),
                actionProminent: blocked == nil,
                actionMuted: blocked != nil,
                onAction: {
                    if let blocked {
                        blockedActionAlert = blocked
                    } else {
                        model.loadLocalSpeechModelIntoRAM(.qwen3_17B)
                    }
                }
            )
            .swipeActions(edge: .trailing) {
                if !speechLocked {
                    Button(L("Delete"), role: .destructive) {
                        model.deleteLocal17BModel()
                    }
                }
            }
            .accessibilityIdentifier("speech.ane.compile")

        case .compiling(let elapsed):
            LocalModelRow(
                title: name,
                badge: L("Most accurate"),
                subtitle: L("Compiling for ANE… (%d s)", elapsed),
                onCancel: { aneManager.cancelActiveOperation() },
                isWorking: true
            )

        case .ready:
            if aneManager.isLoadedInMemory {
                let blocked = speechLocked ? lockedAlert() : nil
                LocalModelRow(
                    title: name,
                    badge: L("Most accurate"),
                    subtitle: L("Compiled, in RAM, %@", sizeText),
                    actionTitle: L("Unload"),
                    actionProminent: false,
                    actionMuted: blocked != nil,
                    onAction: {
                        if let blocked {
                            blockedActionAlert = blocked
                        } else {
                            model.unloadLocalSpeechModelFromRAM(.qwen3_17B)
                        }
                    }
                )
                .swipeActions(edge: .trailing) {
                    if !speechLocked {
                        Button(L("Delete"), role: .destructive) {
                            model.deleteLocal17BModel()
                        }
                    }
                }
            } else {
                let blocked = prepareBlockedAlert(for: name, locked: speechLocked, unsupportedReason: unsupportedMemory)
                LocalModelRow(
                    title: name,
                    badge: L("Most accurate"),
                    subtitle: L("Compiled, not in RAM, %@", sizeText),
                    actionTitle: L("Load"),
                    actionProminent: false,
                    actionMuted: blocked != nil,
                    onAction: {
                        if let blocked {
                            blockedActionAlert = blocked
                        } else {
                            model.loadLocalSpeechModelIntoRAM(.qwen3_17B)
                        }
                    }
                )
                .swipeActions(edge: .trailing) {
                    if !speechLocked {
                        Button(L("Delete"), role: .destructive) {
                            model.deleteLocal17BModel()
                        }
                    }
                }
            }

        case .downloadFailed, .failed:
            let blocked = aneManager.store.isDownloaded
                ? prepareBlockedAlert(for: name, locked: speechLocked, unsupportedReason: unsupportedMemory)
                : downloadBlockedAlert(for: name, parts: nil, locked: speechLocked, unsupportedReason: unsupportedDownload)
            LocalModelRow(
                title: name,
                badge: L("Most accurate"),
                subtitle: L("Setup failed. Tap to retry."),
                actionTitle: L("Retry"),
                actionProminent: blocked == nil,
                actionMuted: blocked != nil,
                onAction: {
                    if let blocked {
                        blockedActionAlert = blocked
                    } else if aneManager.store.isDownloaded {
                        model.prepareANEModelSafely()
                    } else {
                        model.downloadLocalSpeechModel(.qwen3_17B)
                    }
                }
            )
        }
    }

    @ViewBuilder
    private func localPackageRow(
        parts: [String],
        title: String,
        badge: String,
        benefit: String,
        bytes: Int64,
        installed: Bool,
        runtimeState: AppModel.LocalModelRuntimeState,
        locked: Bool,
        unsupportedReason: String?,
        onDownload: @escaping () -> Void,
        onLoad: @escaping () -> Void,
        onUnload: @escaping () -> Void
    ) -> some View {
        let sizeText = AppModel.decimalSize(bytes)
        if installed {
            Group {
                switch runtimeState {
                case .installing(let frac):
                    LocalModelRow(
                        title: title,
                        badge: badge,
                        subtitle: L("Installing model files…"),
                        progress: frac,
                        isWorking: frac == nil
                    )
                case .compiling(let secs, let frac):
                    LocalModelRow(
                        title: title,
                        badge: badge,
                        subtitle: secs.map { L("Compiling for ANE… (%d s)", $0) }
                            ?? L("Compiling for ANE (first time takes ~1 min)…"),
                        progress: frac,
                        isWorking: frac == nil
                    )
                case .loading:
                    LocalModelRow(
                        title: title,
                        badge: badge,
                        subtitle: L("Loading into RAM…"),
                        isWorking: true
                    )
                case .inRAM:
                    let blocked = locked ? lockedAlert() : nil
                    LocalModelRow(
                        title: title,
                        badge: badge,
                        subtitle: L("Compiled, in RAM, %@", sizeText),
                        actionTitle: L("Unload"),
                        actionProminent: false,
                        actionMuted: blocked != nil,
                        onAction: {
                            if let blocked {
                                blockedActionAlert = blocked
                            } else {
                                onUnload()
                            }
                        }
                    )
                case .onDisk(let compiled):
                    let blocked = prepareBlockedAlert(for: title, locked: locked, unsupportedReason: unsupportedReason)
                    if compiled {
                        LocalModelRow(
                            title: title,
                            badge: badge,
                            subtitle: L("Compiled, not in RAM, %@", sizeText),
                            actionTitle: L("Load"),
                            actionProminent: false,
                            actionMuted: blocked != nil,
                            onAction: {
                                if let blocked {
                                    blockedActionAlert = blocked
                                } else {
                                    onLoad()
                                }
                            }
                        )
                    } else {
                        LocalModelRow(
                            title: title,
                            badge: badge,
                            subtitle: L("Not compiled, not in RAM, %@", sizeText),
                            actionTitle: L("Compile & load"),
                            actionProminent: blocked == nil,
                            actionMuted: blocked != nil,
                            onAction: {
                                if let blocked {
                                    blockedActionAlert = blocked
                                } else {
                                    onLoad()
                                }
                            }
                        )
                    }
                case .failed:
                    let blocked = prepareBlockedAlert(for: title, locked: locked, unsupportedReason: unsupportedReason)
                    LocalModelRow(
                        title: title,
                        badge: badge,
                        subtitle: L("Setup failed. Tap to retry."),
                        actionTitle: L("Retry"),
                        actionProminent: blocked == nil,
                        actionMuted: blocked != nil,
                        onAction: {
                            if let blocked {
                                blockedActionAlert = blocked
                            } else {
                                onLoad()
                            }
                        }
                    )
                case .notDownloaded:
                    LocalModelRow(
                        title: title,
                        badge: badge,
                        subtitle: "\(benefit), \(sizeText)",
                        statusText: L("Installed")
                    )
                }
            }
            .swipeActions(edge: .trailing) {
                if !locked {
                    Button(L("Delete"), role: .destructive) {
                        model.deleteLocalModelParts(parts)
                    }
                }
            }
        } else if model.isDownloadingLocalParts(parts), let dl = model.download {
            let frac = Double(dl.bytesDone) / Double(max(dl.bytesTotal, 1))
            let subtitle: String = switch dl.phase {
            case .waitingForWiFi: L("Waiting for Wi-Fi")
            case .waitingForNetwork: L("Waiting for the network")
            case .verifying: L("Verifying the download")
            default: L("%@ of %@", AppModel.decimalSize(dl.bytesDone), AppModel.decimalSize(dl.bytesTotal))
            }
            LocalModelRow(
                title: title,
                badge: badge,
                subtitle: subtitle,
                progress: frac,
                onCancel: { model.downloader?.pause() }
            )
        } else if model.isLocalPartsPaused(parts), let dl = model.download {
            let blocked = downloadBlockedAlert(for: title, parts: parts, locked: locked, unsupportedReason: unsupportedReason)
            LocalModelRow(
                title: title,
                badge: badge,
                subtitle: L("%@ of %@", AppModel.decimalSize(dl.bytesDone), AppModel.decimalSize(dl.bytesTotal)),
                actionTitle: L("Resume"),
                actionProminent: blocked == nil,
                actionMuted: blocked != nil,
                onAction: {
                    if let blocked {
                        blockedActionAlert = blocked
                    } else {
                        model.downloader?.resume()
                    }
                }
            )
        } else if model.isLocalPartsFailed(parts) {
            let blocked = downloadBlockedAlert(for: title, parts: parts, locked: locked, unsupportedReason: unsupportedReason)
            LocalModelRow(
                title: title,
                badge: badge,
                subtitle: L("Setup failed. Tap to retry."),
                actionTitle: L("Retry"),
                actionProminent: blocked == nil,
                actionMuted: blocked != nil,
                onAction: {
                    if let blocked {
                        blockedActionAlert = blocked
                    } else {
                        onDownload()
                    }
                }
            )
        } else {
            let blocked = downloadBlockedAlert(for: title, parts: parts, locked: locked, unsupportedReason: unsupportedReason)
            LocalModelRow(
                title: title,
                badge: badge,
                subtitle: "\(benefit), \(sizeText)",
                actionTitle: model.downloader != nil ? L("Download") : L("Unavailable"),
                actionProminent: false,
                actionMuted: blocked != nil,
                onAction: {
                    if let blocked {
                        blockedActionAlert = blocked
                    } else {
                        onDownload()
                    }
                }
            )
        }
    }
}

/// Secondary diagnostics & advanced engineering controls moved out of primary `LocalANEProviderDetailView`.
struct OnDeviceAdvancedDiagnosticsView: View {
    @ObservedObject var model: AppModel
    @ObservedObject var manager: Qwen3ASRANEModelManager
    @Environment(\.voxtTheme) private var theme

    private var diskGB: Double { Qwen3ASRANEModelStore.availableDiskGB() }
    private var ramGB: Double { Qwen3ASRANEModelStore.physicalMemoryGB() }
    private var coreAISupported: Bool { Qwen3ASRANEModelStore.isCoreAISupported }
    private var isBusy: Bool {
        switch manager.phase {
        case .downloading, .compiling: return true
        default: return false
        }
    }

    var body: some View {
        Form {
            if LocalEngines.available {
                let dual = model.settings.speech.hasLocalCleanupActive
                Section {
                    Picker(L("Memory"), selection: Binding(
                        get: { model.settings.speech.memoryMode },
                        set: { model.settings.speech.localMemory = $0 }
                    )) {
                        ForEach(model.settings.speech.availableMemoryModes, id: \.self) {
                            Text(LocalModelStatus.name($0, dualModel: dual)).tag($0)
                        }
                    }
                    .disabled(model.isScopeLocked(.speechModel))
                    .accessibilityIdentifier("speech.localMemory")
                } header: {
                    VoxtSectionHeader(L("Memory"))
                        .textCase(nil)
                } footer: {
                    Text(
                        dual
                            ? LocalModelStatus.recommendation(model.settings.speech.recommendedMemory)
                            : L("Only on-device speech recognition is enabled, so options apply to that single model.")
                    )
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            Section {
                Picker(L("Download source"), selection: $manager.mirror) {
                    Text(verbatim: "Hugging Face").tag(Qwen3ASRANEMirror.huggingFace)
                    Text(L("HF Mirror (hf-mirror)")).tag(Qwen3ASRANEMirror.hfMirror)
                }
                .disabled(isBusy)
                .onChange(of: manager.mirror) { _, next in
                    model.applyLocalDownloadMirror(next)
                }

                if let downloader = model.downloader {
                    Toggle(L("Use cellular data"), isOn: Binding(
                        get: { model.download?.cellularAllowed ?? false },
                        set: { downloader.allowCellular($0) }
                    ))
                }
            } header: {
                VoxtSectionHeader(L("Downloads"))
                    .textCase(nil)
            } footer: {
                Text(L("Downloads use Hugging Face by default and never switch mirrors automatically."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                VoxtSettingRow(
                    title: L("Apple Core AI (ANE)"),
                    value: coreAISupported ? L("Available") : L("Requires iOS 27+")
                )
                VoxtSettingRow(
                    title: L("Device memory"),
                    value: String(format: "%.1f GB RAM", ramGB)
                )
                VoxtSettingRow(
                    title: L("Free storage"),
                    value: String(format: "%.1f GB", diskGB)
                )
                if manager.store.isDownloaded && !isBusy {
                    Button(role: .destructive) {
                        model.deleteLocal17BModel()
                    } label: {
                        Text(L("Delete downloaded model"))
                    }
                }
                if manager.isLoadedInMemory {
                    Button(L("Unload RAM now")) {
                        manager.unloadWeightsNow()
                    }
                }
            } header: {
                VoxtSectionHeader(L("Device capability"))
                    .textCase(nil)
            }

            if let t = manager.lastTelemetry {
                Section {
                    VoxtSettingRow(title: L("TTFT / Total"), value: String(format: "%.0f ms / %.0f ms", t.ttftMs, t.totalMs))
                    VoxtSettingRow(title: L("Encoder / Prefill"), value: String(format: "%.0f ms / %.0f ms", t.encoderMs, t.prefillMs))
                    VoxtSettingRow(title: L("Decode speed"), value: String(format: "%.1f tok/s (%d tok)", t.decodeTokPerSec, t.decodeTokens))
                    VoxtSettingRow(title: L("App footprint / Thermal"), value: String(format: "%.0f MB (%@)", t.residentMB, localizedThermalState(t.thermalState)))
                } header: {
                    VoxtSectionHeader(L("Last ANE run"))
                        .textCase(nil)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Advanced & diagnostics"))
        .inlineTitle()
        .hideTabBarOnPush()
    }

    private func localizedThermalState(_ raw: String) -> String {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "nominal": return L("Nominal")
        case "fair": return L("Fair")
        case "serious": return L("Serious")
        case "critical": return L("Critical")
        default: return raw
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
        case (true, false):
            if let n = Int(num) {
                return L("Build %d", n)
            }
            return "Build \(num)"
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
