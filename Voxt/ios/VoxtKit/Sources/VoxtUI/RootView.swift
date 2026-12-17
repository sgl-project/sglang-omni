import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// The app's three tabs (Voice, History, Settings) plus the first-open Onboarding walkthrough.
public struct RootView: View {
    @ObservedObject var model: AppModel
    @State private var tab = 0

    public init(model: AppModel) {
        self.model = model
    }

    /// Maps an external `voxt://` deep link to its destination root tab index, if any.
    public static func targetTab(for url: URL) -> Int? {
        if DictationChannel.isRecording(url) { return 0 }
        if DictationChannel.isHistory(url) { return 1 }
        if DictationChannel.isKeyboardMicSettings(url) { return 2 }
        return nil
    }

    public var body: some View {
        Group {
            if let step = model.onboarding.screen {
                OnboardingView(model: model, step: step)
            } else {
                // The banner goes above the tabs, not over them: as a safe-area inset of
                // the TabView it covered each tab's navigation bar, Voice's Cancel too.
                VStack(spacing: 0) {
                    if let wakeError = model.keyboardWakeError {
                        VoxtLiveStrip(
                            label: wakeError,
                            actionTitle: L("Retry"),
                            actionIdentifier: "keyboard.woken.retry",
                            onAction: { Task { await model.activateKeyboardNow() } }
                        )
                    } else if model.keyboardJustWoken && model.keyboardActive {
                        VoxtLiveStrip(
                            label: model.keyboardWokenForNoiseCancel
                                ? L("Noise reduction ready — switch back to speak")
                                : L("Background mic ready — switch back to speak"),
                            actionTitle: L("Dismiss"),
                            actionIdentifier: "keyboard.woken.dismiss",
                            onAction: {
                                model.keyboardJustWoken = false
                                model.keyboardWokenForNoiseCancel = false
                            }
                        )
                    }
                    TabView(selection: $tab) {
                        NavigationStack {
                            VoiceView(
                                model: model,
                                session: model.session,
                                onOpenHistory: { tab = 1 },
                                onOpenSettings: { tab = 2 }
                            )
                        }
                        .tabItem { Label(L("Voice"), systemImage: "sparkles") }
                        .tag(0)

                        NavigationStack { HistoryView(model: model) }
                            .tabItem { Label(L("History"), systemImage: "clock") }
                            .tag(1)

                        NavigationStack { SettingsView(model: model) }
                            .tabItem { Label(L("Settings"), systemImage: "gearshape") }
                            .tag(2)
                    }
                    .environment(\.symbolVariants, .none)
                    .voxtTabBarMinimizeOnScrollDown()
                    .sheet(isPresented: $model.showAppUpdateSheet) {
                        AppUpdateDetailsSheet(model: model)
                    }
                }
            }
        }
        .voxtThemed()
        .environment(\.locale, model.uiLocale)
        .onOpenURL { url in
            if let destination = Self.targetTab(for: url) {
                if DictationChannel.isRecording(url) {
                    model.showAppUpdateSheet = false
                    model.cancelLibrary()
                    model.activeRecordingFocusNonce &+= 1
                } else if DictationChannel.isHistory(url) {
                    model.reloadHistory()
                } else if DictationChannel.isKeyboardMicSettings(url) {
                    model.showAppUpdateSheet = false
                    model.openKeyboardSettingsRequested = true
                    model.keyboardMicFocusNonce &+= 1
                }
                tab = destination
            } else if url.isFileURL {
                model.openLibrary(url)
            }
        }
        .fileImporter(isPresented: $model.choosingLibrary, allowedContentTypes: [.voxtLibrary]) { result in
            switch result {
            case .success(let url):
                model.openLibrary(url)
            case .failure(let error):
                model.libraryMessage = L("Could not import the settings: %@", error.localizedDescription)
            }
        }
        .sheet(isPresented: Binding(
            get: { model.pendingLibrary != nil },
            set: { if !$0 { model.cancelLibrary() } }
        )) {
            if let library = model.pendingLibrary {
                LibraryImportSheet(
                    model: model,
                    library: library,
                    filename: model.pendingLibraryFilename
                )
            }
        }
        .alert(L("Settings"), isPresented: Binding(
            get: { model.libraryMessage != nil },
            set: { if !$0 { model.libraryMessage = nil } }
        )) {
            Button(L("OK"), role: .cancel) { model.libraryMessage = nil }
        } message: {
            Text(model.libraryMessage ?? "")
        }
        .task {
            AppModel.removeExports()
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
