import SwiftUI
import VoxtUI

/// Voxt on iOS: the screens are VoxtUI's, the logic VoxtKit's and the
/// shared core Go's (ios/README.md).
@main
struct VoxtApp: App {
    @StateObject private var model = AppModel.live()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .onOpenURL { url in
                    Task { await model.handleExternalURL(url) } // the keyboard turning its session on
                }
        }
        .onChange(of: phase, initial: true) { _, phase in
            if phase == .active {
                Task { await model.readyKeyboard() } // the keyboard then works in other apps
                Task { await model.checkForAppUpdatesIfNeeded() }
            } else {
                model.keyboardJustWoken = false
                model.saveNow() // settings typed just before leaving
            }
            // Keep active Voice screen recordings running across screen lock / background
            // (UIBackgroundModes=audio + TakeStore periodic flush preserve the raw audio).
        }
    }
}
