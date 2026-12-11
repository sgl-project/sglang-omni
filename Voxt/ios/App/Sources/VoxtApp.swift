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
                    Task { await model.dictation?.open(url) } // the keyboard turning its session on
                }
        }
        .onChange(of: phase) { _, phase in
            if phase == .active {
                Task { await model.readyKeyboard() } // the keyboard then works in other apps
            } else {
                model.saveNow() // settings typed just before leaving
            }
            // The Voice screen's session does not record in the background (the keyboard's has its own).
            if phase == .background && (model.session.state == .starting || model.session.state == .recording) {
                model.session.cancel()
            }
        }
    }
}
