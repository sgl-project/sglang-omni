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

    public var body: some View {
        Group {
            if let step = model.onboarding.screen {
                OnboardingView(model: model, step: step)
            } else {
                // The banner goes above the tabs, not over them: as a safe-area inset of
                // the TabView it covered each tab's navigation bar, Voice's Cancel too.
                VStack(spacing: 0) {
                    if model.keyboardJustWoken {
                        VoxtLiveStrip(
                            label: L("Keyboard awake — switch back to speak"),
                            actionTitle: L("Dismiss"),
                            actionIdentifier: "keyboard.woken.dismiss",
                            onAction: { model.keyboardJustWoken = false }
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
                }
            }
        }
        .voxtThemed()
        .environment(\.locale, model.uiLocale)
        .onOpenURL { url in
            if DictationChannel.isHistory(url) {
                model.reloadHistory()
                tab = 1
            }
        }
        .task { await model.loadCatalogues() }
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
