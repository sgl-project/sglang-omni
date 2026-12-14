import SwiftUI
import UniformTypeIdentifiers
import VoxtBridge
import VoxtKit

/// The app's three tabs: Voice, History and Settings.
public struct RootView: View {
    @ObservedObject var model: AppModel
    @State private var tab = 0

    public init(model: AppModel) {
        self.model = model
    }

    public var body: some View {
        // The banner goes above the tabs, not over them: as a safe-area inset of
        // the TabView it covered each tab's navigation bar, Voice's Cancel too.
        VStack(spacing: 0) {
            if let dictation = model.dictation {
                KeyboardBanner(host: dictation, language: model.settings.general.language, onTurnOff: { model.turnOffKeyboard() })
            }
            TabView(selection: $tab) {
                NavigationStack { VoiceView(model: model, session: model.session) }
                    .tabItem { Label(L("Voice"), systemImage: "mic") }
                    .tag(0)
                NavigationStack { HistoryView(model: model) }
                    .tabItem { Label(L("History"), systemImage: "clock") }
                    .tag(1)
                NavigationStack { SettingsView(model: model) }
                    .tabItem { Label(L("Settings"), systemImage: "gearshape") }
                    .tag(2)
            }
        }
        .environment(\.locale, model.uiLocale)
        .onOpenURL { url in
            if url.isFileURL && url.pathExtension == "voxtlibrary" { // AirDrop, Files: settings from the Mac
                tab = 2
                Task { await model.openLibrary(url) }
                return
            }
            if DictationChannel.isHistory(url) {
                model.reloadHistory()
                tab = 1
            }
        }
        .alert(L("Settings from a file"), isPresented: Binding(get: { model.libraryMessage != nil }, set: { if !$0 { model.libraryMessage = nil } })) {
            Button(L("OK")) { model.libraryMessage = nil }
        } message: {
            Text(model.libraryMessage ?? "")
        }
        .fileImporter(isPresented: $model.choosingLibrary, allowedContentTypes: [.voxtLibrary]) { result in
            if case let .success(url) = result {
                Task { await model.openLibrary(url) }
            }
        }
        .alert(L("Import these settings?"), isPresented: Binding(get: { model.pendingLibrary != nil }, set: { if !$0 { model.cancelLibrary() } })) {
            Button(L("Import")) { model.confirmLibrary() }
                .accessibilityIdentifier("library.confirm")
            Button(L("Cancel"), role: .cancel) { model.cancelLibrary() }
        } message: {
            Text(model.pendingLibrarySummary)
        }
        .task {
            AppModel.removeExports() // a file left by the last run may hold API keys
            await model.loadCatalogues()
        }
    }
}

extension View {
    /// The iOS navigation bar's inline title; nothing elsewhere.
    func inlineTitle() -> some View {
        #if os(iOS)
        navigationBarTitleDisplayMode(.inline)
        #else
        self
        #endif
    }

    /// No automatic capitals or corrections, for URLs, keys and ids.
    func plainInput() -> some View {
        #if os(iOS)
        textInputAutocapitalization(.never).autocorrectionDisabled()
        #else
        autocorrectionDisabled()
        #endif
    }
}
