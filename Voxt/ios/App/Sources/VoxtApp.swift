import CoreSpotlight
import SwiftUI
import VoxtUI

/// Voxt on iOS: the screens are VoxtUI's, the logic VoxtKit's and the
/// shared core Go's (ios/README.md).
@main
struct VoxtApp: App {
    @StateObject private var model = VoxtSystemIntentBridge.shared.resolveOrCreateLiveModel()
    @Environment(\.scenePhase) private var phase
    @State private var didInitialSpotlightRefresh = false

    init() {
        if #available(iOS 18.0, *) {
            VoxtSystemIntentBridge.shared.onSpotlightIndexUpdated = {
                Task { await VoxtSpotlightIndexer.refreshAll() }
            }
        }
    }

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .onOpenURL { url in
                    Task { await model.handleExternalURL(url) } // keyboard session & voxt://summary|recording deep links
                }
                .onContinueUserActivity(CSSearchableItemActionType) { activity in
                    if let identifier = activity.userInfo?[CSSearchableItemActivityIdentifier] as? String {
                        _ = model.openSpotlightItem(identifier: identifier)
                    }
                }
        }
        .onChange(of: phase, initial: true) { _, phase in
            if phase == .active {
                model.noteScenePhaseActive()
                Task { await model.readyKeyboard() } // the keyboard then works in other apps
                Task { await model.checkForAppUpdatesIfNeeded() }
                if model.pendingForegroundRecordFeature != nil {
                    Task { @MainActor in
                        try? await Task.sleep(for: .milliseconds(80))
                        await model.consumePendingForegroundAutoStartRecording()
                    }
                }
                if #available(iOS 18.0, *), !didInitialSpotlightRefresh {
                    didInitialSpotlightRefresh = true
                    Task { await VoxtSpotlightIndexer.refreshAll() }
                }
            } else {
                model.keyboardJustWoken = false
                model.saveNow() // settings typed just before leaving
                if phase == .background {
                    model.noteScenePhaseBackground()
                }
            }
            // Keep active Voice screen recordings running across screen lock / background
            // (UIBackgroundModes=audio + TakeStore periodic flush preserve the raw audio).
        }
        .onChange(of: model.pendingForegroundRecordFeature) { _, next in
            guard next != nil, phase == .active else { return }
            Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(80))
                await model.consumePendingForegroundAutoStartRecording()
            }
        }
    }
}
