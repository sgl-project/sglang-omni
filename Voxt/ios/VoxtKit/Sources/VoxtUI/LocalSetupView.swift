import SwiftUI
import VoxtDesign
import VoxtKit

/// Monochrome, dismissable progress strip using `VoxtDesign` tokens.
/// Shown on the Voice screen only while a local-model download/preparation is actively running, paused, or failed.
struct LocalSetupCard: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    /// Speech models: the cleanup offer stays there in Recognition only too.
    var offersCleanup = false

    var body: some View {
        if let setup = offersCleanup ? model.cleanupOffer ?? model.localSetup : model.localSetup {
            VoxtCard(surface: .elevated, padding: 14) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(alignment: .center, spacing: 8) {
                        Text(L("Use Voxt on this iPhone"))
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .accessibilityAddTraits(.isHeader)
                        Spacer()
                        Button(L("Hide")) {
                            model.perform(.dismiss)
                        }
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .accessibilityIdentifier("localSetup.hide")
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(setup.lines, id: \.self) {
                            Text($0)
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel(setup.spoken)
                    .accessibilityIdentifier("localSetup.status")
                    if let fraction = setup.fraction {
                        ProgressView(value: fraction)
                            .tint(theme.colors.ink.color)
                            .accessibilityHidden(true)
                    }
                    if setup.network {
                        Toggle(L("Use cellular data"), isOn: Binding(get: { model.download?.cellularAllowed ?? false },
                                                                    set: { model.downloader?.allowCellular($0) }))
                            .accessibilityIdentifier("localSetup.cellular")
                        if model.download?.cellularAllowed != true {
                            Text(L("Downloads over Wi-Fi only."))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    ForEach(setup.actions, id: \.self) { action in
                        Button(action.title) { model.perform(action) }
                            .buttonStyle(.voxt(.primary, fullWidth: true))
                            .accessibilityIdentifier("localSetup.\(action)")
                    }
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("localSetup")
        }
    }
}

/// What the card says and offers, from the download, the loader's readiness and the user's choices.
struct LocalSetup: Equatable {
    enum Action: Hashable {
        case prepare, pause, resume, retryDownload, retryModels, dismiss

        var title: String {
            switch self {
            case .prepare: L("Download and prepare")
            case .pause: L("Pause")
            case .resume: L("Resume")
            case .retryDownload, .retryModels: L("Try again")
            case .dismiss: L("Done")
            }
        }
    }

    var lines: [String] = []
    var fraction: Double?
    /// The cellular choice is shown.
    var network = false
    var actions: [Action] = []

    /// What VoiceOver reads for the status: its lines and the progress, as one element.
    var spoken: String {
        (lines + [fraction.map { L("Progress") + " \(Int(($0 * 100).rounded()))%" }].compactMap { $0 }).joined(separator: ", ")
    }

    /// nil: nothing to show. `download` nil: this build has no download source. `installed`: every file of the catalog's
    /// version is in Models with its size (ModelCatalog.isInstalled), not only listed in its manifest.json. `started`: the user asked for the download once (ModelDownloader.wasStarted).
    /// `acknowledged`: the user tapped Done on the ready card.
    static func make(download: DownloadState?, installed: Bool, started: Bool, shortfall: Int64,
                     readiness: LocalReadiness, speech: AppSettings.Speech, acknowledged: Bool = false) -> LocalSetup? {
        let ready = readiness.asr == .ready && (readiness.cleanup == .ready || !speech.localCleanup)
        guard speech.engine == .local else {
            // an offer, until the user took it once: choosing another engine afterwards is their choice to keep
            guard download == nil || !(started || installed) else { return nil }
            return download.map { offer($0, shortfall: shortfall) } ?? LocalSetup(lines: [L("Downloads are not available in this build.")])
        }
        var out = LocalSetup()
        if let download {
            if speech.localCleanup, readiness.asr == .ready,
               let offer = cleanupOffer(download, installed: installed, readiness: readiness) { return offer }
            // a download that ended in this run and its models ready: say so until Done, instead of the card vanishing
            if download.phase == .ready && ready {
                return acknowledged ? nil : LocalSetup(lines: [L("Ready: use the Voxt keyboard in any app.")], actions: [.dismiss])
            }
            let phase = installed && download.phase == .idle ? .ready : download.phase
            if phase == .idle { return ready ? nil : offer(download, shortfall: shortfall) }
            out = progress(download, phase)
        } else if readiness.asr == .notInstalled {
            out.lines = [L("Downloads are not available in this build.")]
        }
        models(readiness, cleanup: speech.localCleanup, downloaded: download?.phase == .ready, into: &out)
        return out.lines.isEmpty && out.actions.isEmpty ? nil : out
    }

    /// The user asked for a download without the clean-up: its size, and its risk on this iPhone, need their tap. nil while
    /// there is none to add or the recognition is not downloaded yet.
    static func cleanupOffer(_ download: DownloadState, installed: Bool, readiness: LocalReadiness) -> LocalSetup? {
        guard download.cleanupBytes > 0, installed || download.phase == .ready, readiness.cleanup == .notInstalled else { return nil }
        return LocalSetup(lines: [L("You can add cleanup with %@. Download: %@.", download.cleanupModel.name, bytes(download.cleanupBytes))]
                              + (LocalEngines.littleMemory ? [L("This iPhone gives Voxt little memory, so the cleanup is a trial here: iOS may close Voxt while it runs.")] : []),
                          network: true, actions: [.prepare])
    }

    /// Before the first tap: the exact download, the network and the room it needs.
    private static func offer(_ d: DownloadState, shortfall: Int64) -> LocalSetup {
        let size = bytes(d.bytesTotal - d.bytesDone)
        return LocalSetup(lines: [d.cleanupBytes == 0
                               ? L("Voxt's speech recognition and cleanup run on this iPhone, with no API key. Download: %@.", size)
                               : L("Voxt's speech recognition runs on this iPhone, with no API key. Download: %@.", size),
                           shortfall > 0 ? L("Not enough space: free up %@ more.", bytes(shortfall)) : L("Enough free space.")],
                   network: true, actions: [.prepare])
    }

    static func text(_ phase: DownloadState.Phase) -> String? {
        switch phase {
        case .downloading: L("Downloading")
        case .waitingForWiFi: L("Waiting for Wi-Fi")
        case .waitingForNetwork: L("Waiting for the network")
        case .paused: L("Paused")
        case .verifying: L("Verifying the download")
        case .failed(let failure): failure.message
        case .idle, .ready: nil
        }
    }

    private static func progress(_ d: DownloadState, _ phase: DownloadState.Phase) -> LocalSetup {
        var out = LocalSetup()
        guard let state = text(phase) else { return out }
        out.lines = [state]
        if case .failed = phase {
            out.actions = [.retryDownload]
        } else {
            out.lines.append(L("%@ of %@", bytes(d.bytesDone), bytes(d.bytesTotal)))
            out.fraction = Double(d.bytesDone) / Double(max(d.bytesTotal, 1))
            out.actions = [phase == .paused ? .resume : .pause]
        }
        out.network = true
        return out
    }

    /// The models once they are on the iPhone: preparing recognition, then the 4B; a failure says which and offers a retry.
    /// `downloaded`: every part is downloaded, so a 4B still not installed waits for the strain to pass or is stalled.
    private static func models(_ r: LocalReadiness, cleanup: Bool, downloaded: Bool, into out: inout LocalSetup) {
        if let stage = LocalModelStatus.stage(r), stage.step < 4 {
            // the download's share is already shown: it still runs beside the step, so the step says so
            out.lines.append(out.fraction == nil ? L("Step %d of 4: %@", stage.step, stage.text)
                                                 : L("Step %d of 4: %@, while the download continues", stage.step, stage.text))
            if out.fraction == nil { out.fraction = stage.fraction }
        }
        var failed = false
        for (model, name) in [(r.asr, L("Recognition")), (r.cleanup, L("Cleanup"))] {
            switch model {
            case .damaged(let why), .failed(let why, _):
                out.lines.append(L("%@ could not be prepared: %@", name, PackageProblem(why).label))
                failed = true
            default: continue
            }
        }
        if r.asr == .ready && r.cleanup != .ready && cleanup {
            out.lines.append(L("You can dictate; recordings are typed as recognised until the cleanup is ready."))
        }
        if downloaded, cleanup, r.asr == .ready, r.cleanup == .notInstalled {
            out.lines.append(L("The cleanup has not started installing."))
            failed = true
        }
        if failed { out.actions.append(.retryModels) }
    }

    static func bytes(_ n: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowsNonnumericFormatting = false  // "0 bytes", not "Zero KB"
        return formatter.string(fromByteCount: n)
    }
}

extension DownloadFailure {
    /// Why the download stopped, for the card; Try again continues from what was verified.
    var message: String {
        switch self {
        case .insufficientSpace(let needed, let available):
            L("Not enough space: free up %@ more, then try again.", LocalSetup.bytes(needed - available))
        case .server(let status): L("The download server answered with error %d. Try again later.", status)
        case .corruptChunk: L("Part of the download kept arriving damaged. Try again.")
        case .badCatalog, .unsafePath, .fileMismatch: L("The download does not match this build's model list. Try again later.")
        case .storage(let why): L("The download could not be saved: %@", why)
        }
    }
}
