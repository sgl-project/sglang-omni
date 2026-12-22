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
    @StateObject private var model = AppModel.live()
    @Environment(\.scenePhase) private var phase
    @UIApplicationDelegateAdaptor private var delegate: AppDelegate
    #if canImport(VoxtLocal)
    private let models = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("Models", isDirectory: true)
    #endif

    init() {
        #if canImport(VoxtLocal)
        // Experimental (project.local.yml): the local models, downloaded in the app (P0 UI), copied into Documents/Models
        // with the Files app, or (H3) into Documents/Import; they install checked, file by file.
        let downloader = Self.modelDownloader(reuse: models)
        AppDelegate.downloader = downloader
        LocalInstall.checkCompileCache(models: models)
        LocalInstall.register(models: models, incoming: models.deletingLastPathComponent().appendingPathComponent("Import", isDirectory: true),
                              downloaded: downloader?.readyFolder, compileCache: LocalInstall.compileCache,
                              refused: { [models] in downloader?.refusedCleanup(in: models) })
        #endif
    }

    #if canImport(VoxtLocal)
    /// The build's model catalog (catalog.json in the app) and download base URL (VoxtModelBaseURL, from the
    /// VOXT_MODEL_BASE_URL build setting); nil without both: the app says downloads are not available in this build.
    private static func modelDownloader(reuse models: URL) -> ModelDownloader? {
        func bundled(_ name: String) -> Data? { Bundle.main.url(forResource: name, withExtension: "json").flatMap { try? Data(contentsOf: $0) } }
        return ModelDownloader.forBuild(catalog: bundled("catalog"), smallCatalog: bundled("catalog-small"),
                                 baseURL: Bundle.main.object(forInfoDictionaryKey: "VoxtModelBaseURL") as? String, models: models)
    }
    #endif

    /// Loads the local models at launch when they are chosen, so the first recording does not wait minutes for them.
    /// (onChange(of: scenePhase) does not fire for the launch itself.)
    private func preloadLocalModels() {
        #if canImport(VoxtLocal)
        if let downloader = AppDelegate.downloader { model.attach(downloader, models: models) }
        LocalEngines.preload(model.settings.speech)
        #endif
    }

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
                .task {
                    // diagnostics (off by default): whether Voxt was on screen when a keyboard press reached it
                    model.dictation?.appState = {
                        MainActor.assumeIsolated {
                            switch UIApplication.shared.applicationState {
                            case .active: "active"
                            case .inactive: "inactive"
                            default: "background"
                            }
                        }
                    }
                    preloadLocalModels()
                }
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

/// Hands the model download's background session events to its downloader (FETCH).
final class AppDelegate: NSObject, UIApplicationDelegate {
    #if canImport(VoxtLocal)
    nonisolated(unsafe) static var downloader: ModelDownloader?
    #endif

    func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        #if canImport(VoxtLocal)
        if let downloader = Self.downloader { return downloader.handleBackgroundEvents(completionHandler) }
        #endif
        completionHandler()
    }
}
