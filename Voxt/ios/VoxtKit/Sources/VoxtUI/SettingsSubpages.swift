import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Consolidated Group 1 subpage: Writing & Style (Transcribe, Translate, Rewrite).
struct WritingStyleSettings: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    private var transcribeSummary: String {
        if !model.settings.transcribe.cleanup { return L("Raw") }
        return model.settings.transcribe.structure ? L("Lists and paragraphs") : L("Clean up speech")
    }

    var body: some View {
        Form {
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
                    VoxtSettingRow(title: L("Transcribe"), value: transcribeSummary)
                }
                .accessibilityIdentifier("writing.transcribe")

                NavigationLink {
                    TranslateSettings(model: model)
                } label: {
                    VoxtSettingRow(
                        title: L("Translate"),
                        value: model.languageName(model.settings.translate.targetLanguage)
                    )
                }
                .accessibilityIdentifier("writing.translate")

                NavigationLink {
                    FeatureSettingsView(title: L("Rewrite"), feature: $model.settings.rewrite, structure: false)
                } label: {
                    VoxtSettingRow(
                        title: L("Rewrite"),
                        value: model.settings.rewrite.cleanup ? L("Clean up speech") : L("Raw")
                    )
                }
                .accessibilityIdentifier("writing.rewrite")
            } header: {
                VoxtSectionHeader(L("Features"))
                    .textCase(nil)
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Writing"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}

/// Consolidated Group 1 subpage: Languages (App language, Main language, Other languages).
struct LanguagesSettings: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Form {
            Section {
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
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Languages"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}

/// Consolidated Group 1 subpage: Dictionary & Snippets.
struct DictionaryAndSnippetsSettings: View {
    @ObservedObject var model: AppModel

    private var dictionarySummary: String {
        if !model.settings.dictionary.enabled { return L("Off") }
        let count = model.settings.dictionary.terms.count
        return count == 0 ? L("On") : "\(count)"
    }

    var body: some View {
        Form {
            Section {
                NavigationLink {
                    DictionarySettings(model: model)
                } label: {
                    VoxtSettingRow(title: L("Dictionary"), value: dictionarySummary)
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
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Vocabulary"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}

/// Consolidated Group 3 subpage: Sync & Backup (iCloud, Desktop sync, .voxtlibrary transfer, Reset data).
struct SyncAndBackupSettings: View {
    @ObservedObject var model: AppModel
    @State private var includeExportKeys = false
    @State private var exportedLibraryURL: URL?
    @State private var exportLibraryError: String?
    @State private var confirmResetStep1 = false
    @State private var confirmResetStep2 = false
    @State private var resetCompletedNotice = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        Form {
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
                .disabled(model.isScopeLocked(.iCloudSync))
                .accessibilityIdentifier("settings.icloudSync")

                if let syncProvider = model.syncProvider {
                    HStack {
                        let syncActive: Bool = {
                            switch model.syncStatus {
                            case .syncing: return true
                            case .idle(let lastSynced): return lastSynced != nil
                            case .localOnly, .failed: return false
                            }
                        }()
                        VoxtSettingRow(
                            title: L("Desktop sync"),
                            subtitle: syncProvider.displayName,
                            value: syncActive ? L("Active") : nil
                        )
                        Button(model.syncStatus == .syncing ? L("Syncing…") : L("Sync now")) {
                            Task { await model.syncWithDesktop() }
                        }
                        .buttonStyle(.voxt(.secondary, size: .compact))
                        .disabled(model.syncStatus == .syncing)
                    }
                    if case .failed(let msg) = model.syncStatus {
                        VoxtNotice(tone: .error, message: VoxtErrorDisplay.message(for: msg))
                            .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                            .listRowBackground(Color.clear)
                    }
                }
            } header: {
                VoxtSectionHeader(L("Cloud sync"))
                    .textCase(nil)
            } footer: {
                if model.isScopeLocked(.iCloudSync), let notice = model.managedOrganizationNotice {
                    Text(notice)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            Section {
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
                .disabled(model.readingLibrary || model.isScopeLocked(.importExport))
                .accessibilityIdentifier("settings.library.import")

                Button {
                    exportLibraryError = nil
                    Task {
                        do {
                            exportedLibraryURL = try await model.exportLibrary(includeKeys: includeExportKeys)
                        } catch {
                            exportLibraryError = VoxtErrorDisplay.message(for: error)
                        }
                    }
                } label: {
                    HStack {
                        VoxtSettingRow(title: L("Export settings…"))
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
                .disabled(model.exportingLibrary || model.isScopeLocked(.importExport))
                .accessibilityIdentifier("settings.library.export")

                Toggle(isOn: $includeExportKeys) {
                    VoxtSettingRow(
                        title: L("Include API keys in export"),
                        subtitle: L("Includes plain-text keys when on; resets automatically after sharing"),
                        subtitleLineLimit: nil
                    )
                }
                .disabled(model.exportingLibrary || model.isScopeLocked(.importExport) || model.isScopeLocked(.providers))
                .accessibilityIdentifier("settings.library.keys")

                if includeExportKeys {
                    VoxtNotice(
                        tone: .warning,
                        message: L("The exported file will hold your API keys in plain text. Send it only to your own devices via AirDrop, and delete it once imported.")
                    )
                    .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                    .listRowBackground(Color.clear)
                }

                if let exportLibraryError {
                    VoxtNotice(
                        tone: .error,
                        message: L("Could not export the settings: %@", exportLibraryError)
                    )
                    .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                    .listRowBackground(Color.clear)
                }
            } header: {
                VoxtSectionHeader(L("Transfer settings"))
                    .textCase(nil)
            } footer: {
                if (model.isScopeLocked(.iCloudSync) || model.isScopeLocked(.importExport) || model.isScopeLocked(.providers)),
                   let notice = model.managedOrganizationNotice {
                    Text(notice)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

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
                .disabled(model.isScopeLocked(.resetData))
                .accessibilityIdentifier("settings.resetAllData")
            } footer: {
                if model.isScopeLocked(.resetData), let notice = model.managedOrganizationNotice {
                    Text(notice)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Sync"))
        .inlineTitle()
        .hideTabBarOnPush()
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
}
