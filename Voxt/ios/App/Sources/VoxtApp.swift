import CoreSpotlight
import SwiftUI
import VoxtKit
import VoxtUI
#if canImport(VoxtLocal)
import VoxtLocal
#endif

/// Voxt on iOS: the screens are VoxtUI's, the logic VoxtKit's and the
/// shared core Go's (ios/README.md).
@main
struct VoxtApp: App {
    @StateObject private var model = VoxtSystemIntentBridge.shared.resolveOrCreateLiveModel()
    @Environment(\.scenePhase) private var phase
    @State private var didInitialSpotlightRefresh = false
    @UIApplicationDelegateAdaptor private var delegate: AppDelegate
    #if canImport(VoxtLocal)
    private let models = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("Models", isDirectory: true)
    #endif

    init() {
        CoreAICompile.useOneCopy()
        #if canImport(VoxtLocal)
        // Experimental (project.local.yml): the local models, downloaded in the app, copied into Documents/Models with
        // the Files app, or into Documents/Import; they install checked, file by file.
        TakeLog.shared = .forApp(documents: models.deletingLastPathComponent())
        let catalog = Bundle.main.url(forResource: "catalog", withExtension: "json").flatMap { try? Data(contentsOf: $0) }
        // nil without a catalog and a base URL: the app says downloads are not available in this build
        let downloader = ModelDownloader.forBuild(
            catalog: catalog, baseURL: Bundle.main.object(forInfoDictionaryKey: "VoxtModelBaseURL") as? String, models: models)
        AppDelegate.downloader = downloader
        LocalInstall.checkCompileCache(models: models)
        LocalInstall.register(models: models, incoming: models.deletingLastPathComponent().appendingPathComponent("Import", isDirectory: true),
                              downloaded: downloader?.readyFolder, compileCache: LocalInstall.compileCache,
                              refused: { [models] in ModelDownloader.refusedCleanup(in: models, catalog: catalog) })
        #endif
        if #available(iOS 18.0, *) {
            VoxtSystemIntentBridge.shared.onSpotlightIndexUpdated = {
                Task { await VoxtSpotlightIndexer.refreshAll() }
            }
        }
    }

    var body: some Scene {
        WindowGroup {
            #if DEBUG
            if let kbScene = ProcessInfo.processInfo.environment["VOXT_TEST_KEYBOARD_SCENE"], !kbScene.isEmpty {
                KeyboardAuditHostView(scene: kbScene)
            } else {
                mainAppContent
            }
            #else
            mainAppContent
            #endif
        }
        .onChange(of: phase, initial: true) { _, phase in
            // Keep foreground transfers alive across transient `.inactive` overlays (Control Center, Face ID, system alerts).
            model.aneModelManager.setForeground(phase != .background)
            #if canImport(VoxtLocal)
            AppDelegate.downloader?.setForeground(phase != .background)
            if phase != .inactive { TakeLog.shared?.status(phase == .active ? "foreground" : "background") }
            #endif
            if phase == .active {
                model.noteScenePhaseActive()
                Task { await model.cameToForeground() } // the keyboard then works in other apps
                if ProcessInfo.processInfo.environment["VOXT_DISABLE_UPDATE_CHECK"] != "1" {
                    Task(priority: .utility) { await model.checkForAppUpdatesIfNeeded() }
                }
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
                model.saveIfDirty() // settings typed just before leaving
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

    private var mainAppContent: some View {
        RootView(model: model)
                #if canImport(VoxtLocal)
                .task {
                    // loads at launch when chosen, so the first recording does not wait minutes for the models
                    if let downloader = AppDelegate.downloader { model.attach(downloader, models: models) }
                    LocalEngines.preload(model.settings.speech)
                    if #available(iOS 18.0, *) {
                        VoxtAppShortcutsProvider.updateAppShortcutParameters()
                    }
                }
                #endif
                .onOpenURL { url in
                    Task { await model.handleExternalURL(url) } // keyboard session & voxt://summary|recording deep links
                }
                .onContinueUserActivity(CSSearchableItemActionType) { activity in
                    if let identifier = activity.userInfo?[CSSearchableItemActivityIdentifier] as? String {
                        _ = model.openSpotlightItem(identifier: identifier)
                    }
                }
    }
}

/// Hands a model download's background session events to its downloader.
final class AppDelegate: NSObject, UIApplicationDelegate {
    #if canImport(VoxtLocal)
    nonisolated(unsafe) static var downloader: ModelDownloader?
    #endif

    func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        _ = VoxtSystemIntentBridge.shared.resolveOrCreateLiveModel()  // it makes the 1.7B's downloader
        ModelDownloader.handleBackgroundEvents(of: identifier, completionHandler)
    }
}
