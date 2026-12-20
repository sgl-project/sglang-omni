import SwiftUI
import VoxtUI
#if canImport(VoxtLocal)
import VoxtKit
import VoxtBridge
import VoxtLocal
#endif

/// Voxt on iOS: the screens are VoxtUI's, the logic VoxtKit's and the
/// shared core Go's (ios/README.md).
@main
struct VoxtApp: App {
    @StateObject private var model = AppModel.live()
    @Environment(\.scenePhase) private var phase

    init() {
        #if canImport(VoxtLocal)
        // Experimental (project.local.yml): the local models, copied into Documents/Models with the Files app, or (H3)
        // into Documents/Import, from where they install checked, file by file, at launch or the next foreground.
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        LocalInstall.register(models: documents.appendingPathComponent("Models", isDirectory: true),
                              incoming: documents.appendingPathComponent("Import", isDirectory: true),
                              gaps: DictationChannel.appGroup.flatMap { UserDefaults(suiteName: $0) })
        #endif
    }

    /// Loads the local models at launch when they are chosen, so the first recording does not wait minutes for them.
    /// (onChange(of: scenePhase) does not fire for the launch itself.)
    private func preloadLocalModels() {
        #if canImport(VoxtLocal)
        // D7: a test driver launches with VOXT_TEST_EVENTS=1 so the app and the keyboard log ids, hashes and times.
        // AU2: later launches from the home screen keep logging while events-on is there, as the keyboard does.
        let channel = DictationChannel.shared()
        if ProcessInfo.processInfo.environment["VOXT_TEST_EVENTS"] == "1" { channel?.turnEventsOn() }
        if let events = channel?.events("app") {
            model.dictation?.eventStream = events
            LocalEngines.events = events  // M3: memory lines on load, release, warning and dictation end
            model.dictation?.appState = {
                switch UIApplication.shared.applicationState { case .active: "active"; case .inactive: "inactive"; default: "background" }
            }
        }
        LocalEngines.preload(model.settings.speech)
        #endif
    }

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .task { preloadLocalModels() }
                .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                    model.memoryWarning()  // M2: the models live in the app; the keyboard extension holds none
                }
                .onOpenURL { url in
                    Task { await model.dictation?.open(url) } // the keyboard turning its session on
                }
        }
        .onChange(of: phase) { _, phase in
            if phase == .active {
                Task { await model.cameToForeground() } // the keyboard then works in other apps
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
