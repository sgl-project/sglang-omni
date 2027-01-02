import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

private struct PushHistoryRouteKey: EnvironmentKey {
    static let defaultValue: (AppModel.HistoryDeepLinkTarget) -> Void = { _ in }
}

extension EnvironmentValues {
    var pushHistoryRoute: (AppModel.HistoryDeepLinkTarget) -> Void {
        get { self[PushHistoryRouteKey.self] }
        set { self[PushHistoryRouteKey.self] = newValue }
    }
}

/// The app's three tabs (Voice, History, Settings) plus the first-open Onboarding walkthrough.
public struct RootView: View {
    private enum RootModalSheet: Identifiable {
        case appUpdate(AppUpdateChannelRelease)
        case featureOnboarding([FeatureSpotlightID])
        case libraryImport(Library, String?)
        case reselectSpeech
        case reselectLanguage

        var id: String {
            switch self {
            case .appUpdate(let release):
                return "update-\(release.latestBuild)"
            case .featureOnboarding(let items):
                return "onboarding-\(items.map(\.rawValue).joined(separator: ","))"
            case .libraryImport(_, let filename):
                return "library-\(filename ?? "import")"
            case .reselectSpeech:
                return "reselect-speech"
            case .reselectLanguage:
                return "reselect-language"
            }
        }
    }

    @ObservedObject var model: AppModel
    @State private var tab = 0
    @State private var voicePath: [AppModel.HistoryDeepLinkTarget] = []
    @State private var historyPath: [AppModel.HistoryDeepLinkTarget] = []
    @Environment(\.voxtTheme) private var theme

    public init(model: AppModel) {
        self.model = model
    }

    /// Maps an external `voxt://` deep link to its destination root tab index, if any.
    public static func targetTab(for url: URL) -> Int? {
        if AppModel.historyDeepLink(for: url) != nil { return 1 }
        if DictationChannel.isRecording(url) { return 0 }
        if DictationChannel.isHistory(url) { return 1 }
        if DictationChannel.isKeyboardMicSettings(url) { return 2 }
        if DictationChannel.isLocalModelsSettings(url) { return 2 }
        return nil
    }

    private var activeRootSheet: RootModalSheet? {
        if model.isAppUpdateMandatory, let release = model.availableAppUpdate {
            return .appUpdate(release)
        }
        if let library = model.pendingLibrary {
            return .libraryImport(library, model.pendingLibraryFilename)
        }
        if let target = model.pendingModelReselection {
            return target == .speech ? .reselectSpeech : .reselectLanguage
        }
        if model.showAppUpdateSheet, let release = model.availableAppUpdate {
            return .appUpdate(release)
        }
        if let items = model.activeFeatureOnboarding, !items.isEmpty {
            return .featureOnboarding(items)
        }
        return nil
    }

    private var activeRootSheetBinding: Binding<RootModalSheet?> {
        Binding(
            get: { activeRootSheet },
            set: { next in
                guard next == nil else { return }
                switch activeRootSheet {
                case .libraryImport:
                    model.cancelLibrary()
                case .appUpdate:
                    if !model.isAppUpdateMandatory {
                        model.showAppUpdateSheet = false
                    }
                case .featureOnboarding:
                    model.dismissFeatureOnboarding(markShownAsSeen: true)
                case .reselectSpeech, .reselectLanguage:
                    model.pendingModelReselection = nil
                case nil:
                    break
                }
            }
        )
    }

    @ViewBuilder
    private func destinationView(for target: AppModel.HistoryDeepLinkTarget) -> some View {
        switch target {
        case .summary(let id):
            if let artifact = model.historyStore.artifact(id: id) {
                SummaryDetailView(model: model, artifact: artifact)
            } else {
                VoxtEmptyState(symbol: "doc.text.magnifyingglass", title: L("No matching history."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            }
        case .recording(let id):
            if let entry = model.historyStore.entry(id: id) {
                HistoryDetail(model: model, entry: entry)
            } else {
                VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching history."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            }
        case .recordingFromSummary(let entryID, let summaryID):
            if let entry = model.historyStore.entry(id: entryID) {
                HistoryDetail(model: model, entry: entry, cameFromSummaryID: summaryID)
            } else {
                VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching history."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            }
        case .unsent(let id):
            if let take = model.unsent.first(where: { $0.id == id }) {
                UnsentTakeDetail(model: model, take: take)
            } else {
                VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching history."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            }
        }
    }

    private func consumePendingHistoryDeepLinkIfReady() {
        guard model.onboarding.isDone, let target = model.pendingHistoryDeepLink else { return }
        tab = 1
        historyPath = [target]
        model.pendingHistoryDeepLink = nil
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
                        HStack(spacing: VoxtSpacing.sp2) {
                            VoxtNotice(tone: .error, message: VoxtErrorDisplay.message(for: wakeError))
                            Button(L("Retry")) {
                                Task { await model.activateKeyboardNow() }
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                            .accessibilityIdentifier("keyboard.woken.retry")
                        }
                        .padding(.horizontal, VoxtSpacing.gutter)
                        .padding(.vertical, VoxtSpacing.sp2)
                        .background(theme.colors.card.color)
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
                    mainTabView
                }
            }
        }
        .voxtThemed(foundationV2: model.uiLab.designFoundationV2)
        .environment(\.locale, model.uiLocale)
        .background(
            Color.clear
                .fileImporter(isPresented: $model.choosingLibrary, allowedContentTypes: [.voxtLibrary]) { result in
                    switch result {
                    case .success(let url):
                        Task { @MainActor in
                            try? await Task.sleep(for: .milliseconds(250))
                            model.openLibrary(url)
                        }
                    case .failure(let error):
                        model.libraryMessage = L("Could not import the settings: %@", VoxtErrorDisplay.message(for: error))
                    }
                }
        )
        .sheet(item: activeRootSheetBinding) { sheet in
            switch sheet {
            case .appUpdate(let release):
                AppUpdateDetailsSheet(model: model, release: release)
                    .voxtThemed(foundationV2: model.uiLab.designFoundationV2)
            case .featureOnboarding(let items):
                FeatureOnboardingSheet(model: model, items: items)
                    .voxtThemed(foundationV2: model.uiLab.designFoundationV2)
            case .libraryImport(let library, let filename):
                LibraryImportSheet(
                    model: model,
                    library: library,
                    filename: filename
                )
                .voxtThemed(foundationV2: model.uiLab.designFoundationV2)
            case .reselectSpeech:
                ActiveSpeechPickerSheet(
                    model: model,
                    headerNotice: L("Select a configured speech model before recording, or switch to Apple Speech.")
                )
                    .voxtThemed(foundationV2: model.uiLab.designFoundationV2)
            case .reselectLanguage:
                ActiveLanguagePickerSheet(
                    model: model,
                    headerNotice: L("Select a configured language model before recording, or turn off cleanup.")
                )
                    .voxtThemed(foundationV2: model.uiLab.designFoundationV2)
            }
        }
        .onChange(of: model.requestedRootTab) { _, next in
            if let next {
                tab = next
                model.requestedRootTab = nil
            }
        }
        .onChange(of: model.pendingHistoryDeepLink, initial: true) { _, _ in
            consumePendingHistoryDeepLinkIfReady()
        }
        .onChange(of: model.onboarding.isDone) { _, _ in
            consumePendingHistoryDeepLinkIfReady()
        }
        .alert(L("Settings"), isPresented: Binding(
            get: { model.libraryMessage != nil },
            set: { if !$0 { model.libraryMessage = nil } }
        )) {
            Button(L("OK"), role: .cancel) { model.libraryMessage = nil }
        } message: {
            Text(model.libraryMessage ?? "")
        }
        .alert(L("Apply configuration?"), isPresented: Binding(
            get: { model.pendingProvisioningProfile != nil },
            set: { if !$0 { model.cancelPendingProvisioningProfile() } }
        )) {
            Button(L("Apply")) { model.confirmPendingProvisioningProfile() }
            Button(L("Cancel"), role: .cancel) { model.cancelPendingProvisioningProfile() }
        } message: {
            Text((model.pendingProvisioningProfile?.summaryLines ?? []).joined(separator: "\n"))
        }
        .task {
            AppModel.removeExports()
            await model.loadCatalogues()
            model.evaluateFeatureOnboardingIfNeeded()
        }
    }

    private var mainTabView: some View {
        TabView(selection: $tab) {
            NavigationStack(path: $voicePath) {
                VoiceView(
                    model: model,
                    session: model.session
                )
                .navigationDestination(for: AppModel.HistoryDeepLinkTarget.self) { target in
                    destinationView(for: target)
                }
            }
            .environment(\.pushHistoryRoute) { target in
                voicePath.append(target)
            }
            .tabItem { Label(L("Voice"), systemImage: "sparkles") }
            .tag(0)

            NavigationStack(path: $historyPath) {
                HistoryView(model: model)
                    .navigationDestination(for: AppModel.HistoryDeepLinkTarget.self) { target in
                        destinationView(for: target)
                    }
            }
            .environment(\.pushHistoryRoute) { target in
                historyPath.append(target)
            }
            .tabItem { Label(L("History"), systemImage: "clock") }
            .tag(1)

            NavigationStack { SettingsView(model: model) }
                .tabItem { Label(L("Settings"), systemImage: "gearshape") }
                .tag(2)
        }
        .environment(\.symbolVariants, .none)
        .voxtTabBarMinimizeOnScrollDown()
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

    /// Hides the bottom Liquid Glass tab bar on pushed secondary screens.
    func hideTabBarOnPush() -> some View {
        #if os(iOS)
        toolbar(.hidden, for: .tabBar)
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
