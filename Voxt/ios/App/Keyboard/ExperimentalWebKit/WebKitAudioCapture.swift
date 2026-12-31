import AVFoundation
import Foundation
import UIKit
import VoxtBridge
import WebKit

/// Isolated, lazily-instantiated hidden `WKWebView` bridge that captures 16 kHz
/// mono PCM16 audio via `navigator.mediaDevices.getUserMedia` inside the keyboard
/// extension.
///
/// Completely decoupled from `VoxtKit` / `MicRecorder` / `DictationHost`.
/// Deleting this `ExperimentalWebKit/` folder removes the entire feature cleanly.
@MainActor
final class WebKitAudioCapture: NSObject {
    enum CaptureError: LocalizedError {
        case unavailable(String)
        case timedOut
        case emptyAudio

        var errorDescription: String? {
            switch self {
            case .unavailable(let reason): return reason
            case .timedOut: return "WebKit microphone capture timed out."
            case .emptyAudio: return "No speech was heard."
            }
        }
    }

    struct CapturedAudio {
        let fullPCM: Data
        let trailingPCM: Data
    }

    /// Append-only background disk spool so continuous recordings of arbitrary length
    /// (10–30+ min) keep O(1) RAM (<= 32 KB staging buffer) in the keyboard extension.
    private final class DiskAudioSpool: @unchecked Sendable {
        private let queue = DispatchQueue(label: "voxt.webkit.audioSpool", qos: .utility)
        private var fileURL: URL?
        private var handle: FileHandle?

        deinit {
            let url = fileURL
            let fh = handle
            queue.async {
                try? fh?.close()
                if let url {
                    try? FileManager.default.removeItem(at: url)
                }
            }
        }

        func reset() {
            queue.async {
                self.closeAndRemoveLocked()
                self.openFreshLocked()
            }
        }

        func append(_ data: Data, mirrorTo channel: DictationChannel?) {
            guard !data.isEmpty else { return }
            queue.async {
                self.writeLocked(data)
                channel?.appendActiveInKeyboardSpool(data)
            }
        }

        func flushOnly(trailing: Data, mirrorTo channel: DictationChannel?) {
            queue.sync {
                if !trailing.isEmpty {
                    self.writeLocked(trailing)
                    channel?.appendActiveInKeyboardSpool(trailing)
                }
            }
        }

        func flushAndReadAll(trailing: Data, mirrorTo channel: DictationChannel?) -> Data {
            queue.sync {
                if !trailing.isEmpty {
                    self.writeLocked(trailing)
                    channel?.appendActiveInKeyboardSpool(trailing)
                }
                guard let url = self.fileURL else { return Data() }
                if let fh = self.handle {
                    try? fh.synchronize()
                }
                return (try? Data(contentsOf: url)) ?? Data()
            }
        }

        func clear() {
            queue.async {
                self.closeAndRemoveLocked()
            }
        }

        private func openFreshLocked() {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("voxt_webkit_spool_\(UUID().uuidString).pcm")
            #if os(iOS)
            let attrs: [FileAttributeKey: Any] = [
                .protectionKey: FileProtectionType.completeUntilFirstUserAuthentication
            ]
            #else
            let attrs: [FileAttributeKey: Any]? = nil
            #endif
            FileManager.default.createFile(atPath: url.path, contents: nil, attributes: attrs)
            fileURL = url
            handle = try? FileHandle(forWritingTo: url)
        }

        private func writeLocked(_ data: Data) {
            if fileURL == nil {
                openFreshLocked()
            }
            if handle == nil, let url = fileURL {
                handle = try? FileHandle(forWritingTo: url)
            }
            guard let fh = handle else { return }
            do {
                try fh.seekToEnd()
                try fh.write(contentsOf: data)
            } catch {
                try? fh.close()
                handle = nil
            }
        }

        private func closeAndRemoveLocked() {
            if let fh = handle {
                try? fh.close()
                handle = nil
            }
            if let url = fileURL {
                try? FileManager.default.removeItem(at: url)
                fileURL = nil
            }
        }
    }

    private weak var hostView: UIView?
    private let onDiagnostic: (@MainActor (String, String) -> Void)?
    private let sharedChannel: DictationChannel?
    private let diskSpool = DiskAudioSpool()
    private var webView: WKWebView?
    private var pageLoaded = false
    private var pendingStart = false
    private var capturing = false
    private var receivedAudioFrames = false
    private var hasAutoRetriedStart = false
    private var startupWatchdog: Task<Void, Never>?
    private var audioFrameWatchdog: Task<Void, Never>?
    private var stopWatchdog: Task<Void, Never>?
    private var onLevel: (@MainActor (Float) -> Void)?
    private var onChunk: (@MainActor (Data) -> Void)?
    private var onInputDevice: (@MainActor (String?) -> Void)?
    private var onStarted: (@MainActor () -> Void)?
    private var onFailure: (@MainActor (String) -> Void)?
    private var onAudio: (@MainActor (Result<CapturedAudio, Error>) -> Void)?
    private var onAvailableInputs: (@MainActor ([AudioInputOption]) -> Void)?
    private var webKitInputs: [WebKitAudioDeviceSnapshot] = []
    private var switchCompletion: (@MainActor (Result<String?, Error>) -> Void)?
    private var routeObserver: NSObjectProtocol?
    var preferredInput: PreferredAudioInput?
    var isCapturing: Bool { capturing }
    /// Tiny O(1) RAM staging buffer (<= 32 KB = ~1 s @ 16 kHz PCM16) flushed to `diskSpool`.
    private var stagingBuffer = Data()
    private var totalSpooledBytes = 0
    private static let stagingFlushThreshold = 32_768
    private static let minimumRescuablePCMBytes = 16_000 // 0.5 s @ 16 kHz mono PCM16

    private var startRequestedAt: ContinuousClock.Instant?
    private var firstFrameDelayMs: Int = -1
    private var startedCallbackFallbackTask: Task<Void, Never>?
    private var didFireStartedCallback = false

    var currentCapturedPCM: Data {
        let remaining = stagingBuffer
        if !remaining.isEmpty {
            stagingBuffer.removeAll(keepingCapacity: false)
        }
        return diskSpool.flushAndReadAll(trailing: remaining, mirrorTo: sharedChannel)
    }
    var lastStartDelayMs: Int { firstFrameDelayMs }

    private static let handlerName = "voxtAudio"

    init(hostView: UIView?, channel: DictationChannel? = nil, onDiagnostic: (@MainActor (String, String) -> Void)? = nil) {
        self.hostView = hostView
        self.onDiagnostic = onDiagnostic
        self.sharedChannel = channel ?? DictationChannel.shared()
        super.init()
        let session = AVAudioSession.sharedInstance()
        routeObserver = NotificationCenter.default.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: session,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.onAvailableInputs?(self.availableAudioInputs())
                if self.capturing && self.pageLoaded {
                    self.webView?.evaluateJavaScript("if (window.__voxtListInputs) { window.__voxtListInputs(); } 0;")
                }
            }
        }
    }

    deinit {
        if let routeObserver {
            NotificationCenter.default.removeObserver(routeObserver)
        }
    }

    func setAvailableInputsHandler(_ handler: (@MainActor ([AudioInputOption]) -> Void)?) {
        onAvailableInputs = handler
    }

    func availableAudioInputs() -> [AudioInputOption] {
        let ports = (AVAudioSession.sharedInstance().availableInputs ?? []).map { port in
            AudioInputOption(
                id: port.uid,
                name: port.portName,
                portType: port.portType.rawValue,
                isBuiltIn: port.portType == .builtInMic
            )
        }
        return AudioInputOption.mergeWebKitDevices(webKitInputs, sessionPorts: ports)
    }

    private func applyWebKitDevices(from dict: [String: Any]) {
        guard let rawDevices = dict["devices"] as? [[String: Any]] else { return }
        let snapshots: [WebKitAudioDeviceSnapshot] = rawDevices.compactMap { entry in
            guard let label = (entry["label"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !label.isEmpty else {
                return nil
            }
            let id = (entry["id"] as? String) ?? ""
            let isBuiltIn = (entry["isBuiltIn"] as? Bool) ?? false
            return WebKitAudioDeviceSnapshot(id: id, label: label, isBuiltIn: isBuiltIn)
        }
        if webKitInputs != snapshots {
            webKitInputs = snapshots
            onAvailableInputs?(availableAudioInputs())
        }
    }

    private func preferredJSArguments() -> (mode: String, labelLiteral: String) {
        guard let pref = preferredInput, pref.uid != nil || pref.name != nil else {
            return ("auto", "\"\"")
        }
        let mode = pref.isBuiltIn ? "builtin" : "external"
        let rawLabel = pref.name ?? ""
        let escaped: String
        if let data = try? JSONEncoder().encode(rawLabel), let json = String(data: data, encoding: .utf8) {
            escaped = json
        } else {
            escaped = "\"\""
        }
        return (mode, escaped)
    }

    func switchInput(
        to option: AudioInputOption?,
        completion: @escaping @MainActor (Result<String?, Error>) -> Void
    ) {
        preferredInput = option.map {
            PreferredAudioInput(uid: $0.id, name: $0.name, isBuiltIn: $0.isBuiltIn)
        }
        guard capturing, pageLoaded, let webView else {
            completion(.success(option?.name))
            return
        }
        switchCompletion = completion
        let args = preferredJSArguments()
        webView.evaluateJavaScript(
            "if (window.__voxtSwitchInput) { window.__voxtSwitchInput('\(args.mode)', \(args.labelLiteral)); } 0;"
        ) { [weak self] _, error in
            if let error {
                Task { @MainActor [weak self] in
                    let cb = self?.switchCompletion
                    self?.switchCompletion = nil
                    cb?(.failure(error))
                }
            }
        }
    }

    /// Pre-warms the hidden `WKWebView` and `AudioContext` after the keyboard is on screen
    /// (without touching the microphone or showing the orange indicator) so tapping Start
    /// skips WebKit's cold `AudioContext` creation delay.
    func prewarm() {
        guard let hostView, hostView.window != nil, hostView.bounds.width > 0 else { return }
        ensureWebView(in: hostView)
        if pageLoaded && !capturing && !pendingStart {
            triggerJSWarmContext()
        }
    }

    private var shouldPreferBuiltInMic: Bool {
        let session = AVAudioSession.sharedInstance()
        return session.isOtherAudioPlaying
            && session.currentRoute.outputs.contains { $0.portType == .bluetoothA2DP }
            && !session.currentRoute.inputs.contains { $0.portType == .bluetoothHFP }
            && !session.currentRoute.outputs.contains { $0.portType == .bluetoothHFP }
    }

    private var hasExternalAudioInput: Bool {
        let session = AVAudioSession.sharedInstance()
        let builtInPorts: Set<AVAudioSession.Port> = [.builtInMic]
        let externalOutputs: Set<AVAudioSession.Port> = [
            .bluetoothHFP, .bluetoothA2DP, .bluetoothLE, .carAudio, .headphones, .usbAudio
        ]
        let hasAvail = (session.availableInputs ?? []).contains { !builtInPorts.contains($0.portType) }
        let hasRouteIn = session.currentRoute.inputs.contains { !builtInPorts.contains($0.portType) }
        let hasRouteOut = session.currentRoute.outputs.contains { externalOutputs.contains($0.portType) }
        let hasWebKitExternal = webKitInputs.contains { !$0.isBuiltIn }
        return hasAvail || hasRouteIn || hasRouteOut || hasWebKitExternal
    }

    func start(
        onLevel: @escaping @MainActor (Float) -> Void,
        onChunk: (@MainActor (Data) -> Void)? = nil,
        onInputDevice: (@MainActor (String?) -> Void)? = nil,
        onStarted: (@MainActor () -> Void)? = nil,
        onFailure: @escaping @MainActor (String) -> Void
    ) -> Bool {
        guard let hostView, hostView.window != nil, hostView.bounds.width > 0 else {
            onDiagnostic?("stage", "start_rejected_no_window")
            return false
        }
        self.onLevel = onLevel
        self.onChunk = onChunk
        self.onInputDevice = onInputDevice
        self.onStarted = onStarted
        self.onFailure = onFailure
        self.onAudio = nil
        stagingBuffer.removeAll(keepingCapacity: false)
        stagingBuffer.reserveCapacity(Self.stagingFlushThreshold)
        totalSpooledBytes = 0
        diskSpool.reset()
        capturing = false
        receivedAudioFrames = false
        hasAutoRetriedStart = false
        startRequestedAt = ContinuousClock.now
        firstFrameDelayMs = -1
        audioFrameWatchdog?.cancel()
        audioFrameWatchdog = nil
        startedCallbackFallbackTask?.cancel()
        startedCallbackFallbackTask = nil
        didFireStartedCallback = false
        stopWatchdog?.cancel()
        stopWatchdog = nil

        ensureWebView(in: hostView)
        pendingStart = true
        if pageLoaded {
            triggerJSStart()
        }
        startStartupWatchdog()
        return true
    }

    func stop(onAudio: @escaping @MainActor (Result<CapturedAudio, Error>) -> Void) {
        startupWatchdog?.cancel()
        startupWatchdog = nil
        audioFrameWatchdog?.cancel()
        audioFrameWatchdog = nil
        startedCallbackFallbackTask?.cancel()
        startedCallbackFallbackTask = nil
        didFireStartedCallback = false
        pendingStart = false
        self.onAudio = onAudio
        guard let webView, pageLoaded else {
            if totalSpooledBytes >= 9600 {
                let fullPCM = currentCapturedPCM
                totalSpooledBytes = 0
                diskSpool.clear()
                finishAudio(.success(CapturedAudio(fullPCM: fullPCM, trailingPCM: Data())))
            } else {
                stagingBuffer.removeAll(keepingCapacity: false)
                totalSpooledBytes = 0
                diskSpool.clear()
                finishAudio(.failure(CaptureError.emptyAudio))
            }
            return
        }
        webView.evaluateJavaScript("if (window.__voxtStop) { window.__voxtStop(); } 0;", completionHandler: nil)
        stopWatchdog?.cancel()
        stopWatchdog = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard let self, !Task.isCancelled else { return }
            if self.totalSpooledBytes >= 9600 {
                let fullPCM = self.currentCapturedPCM
                self.totalSpooledBytes = 0
                self.diskSpool.clear()
                self.finishAudio(.success(CapturedAudio(fullPCM: fullPCM, trailingPCM: Data())))
            } else {
                self.stagingBuffer.removeAll(keepingCapacity: false)
                self.totalSpooledBytes = 0
                self.diskSpool.clear()
                self.finishAudio(.failure(CaptureError.timedOut))
            }
        }
    }

    func cancel() {
        startupWatchdog?.cancel()
        startupWatchdog = nil
        audioFrameWatchdog?.cancel()
        audioFrameWatchdog = nil
        startedCallbackFallbackTask?.cancel()
        startedCallbackFallbackTask = nil
        didFireStartedCallback = false
        stopWatchdog?.cancel()
        stopWatchdog = nil
        pendingStart = false
        capturing = false
        receivedAudioFrames = false
        onLevel = nil
        onChunk = nil
        onInputDevice = nil
        onStarted = nil
        onFailure = nil
        onAudio = nil
        switchCompletion = nil
        stagingBuffer.removeAll(keepingCapacity: false)
        totalSpooledBytes = 0
        diskSpool.clear()
        webView?.evaluateJavaScript("if (window.__voxtCancel) { window.__voxtCancel(); } 0;", completionHandler: nil)
    }

    /// Closes any idle reused `AudioContext` when the keyboard leaves the screen (`viewWillDisappear`)
    /// so iOS backgrounding never leaves a stale `'interrupted'` AudioContext alive across sessions.
    func closeAudioContext() {
        guard !capturing, !pendingStart else { return }
        webView?.evaluateJavaScript("if (window.__voxtCloseContext) { window.__voxtCloseContext(); } 0;", completionHandler: nil)
    }

    /// Completely destroys the hidden `WKWebView` so zero extra RAM is held
    /// when the developer option is turned off.
    func teardown() {
        cancel()
        if let webView {
            webView.configuration.userContentController.removeScriptMessageHandler(forName: Self.handlerName)
            webView.navigationDelegate = nil
            webView.uiDelegate = nil
            webView.removeFromSuperview()
        }
        if let routeObserver {
            NotificationCenter.default.removeObserver(routeObserver)
            self.routeObserver = nil
        }
        webView = nil
        pageLoaded = false
    }

    private func ensureWebView(in hostView: UIView) {
        if let webView {
            if webView.superview !== hostView {
                hostView.insertSubview(webView, at: 0)
            }
            return
        }
        onDiagnostic?("stage", "create_webview")
        let config = WKWebViewConfiguration()
        // Ephemeral data store avoids persistent cache/ServiceWorker SQLite writes
        // inside the memory-constrained keyboard extension container.
        config.websiteDataStore = .nonPersistent()
        config.allowsInlineMediaPlayback = true
        config.allowsAirPlayForMediaPlayback = false
        config.allowsPictureInPictureMediaPlayback = false
        config.mediaTypesRequiringUserActionForPlayback = []
        let controller = WKUserContentController()
        controller.add(WeakScriptMessageHandler(target: self), name: Self.handlerName)
        config.userContentController = controller

        let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 1, height: 1), configuration: config)
        wv.isOpaque = false
        wv.backgroundColor = .clear
        wv.alpha = 0.01
        wv.isUserInteractionEnabled = false
        wv.scrollView.isScrollEnabled = false
        wv.scrollView.isUserInteractionEnabled = false
        wv.isAccessibilityElement = false
        wv.accessibilityElementsHidden = true
        wv.navigationDelegate = self
        wv.uiDelegate = self
        // Always place BEHIND SwiftUI's hosting view so WebKit can never intercept touches.
        hostView.insertSubview(wv, at: 0)
        webView = wv
        pageLoaded = false
        // Load with an HTTPS localhost baseURL so window.isSecureContext === true
        // and navigator.mediaDevices.getUserMedia is available without network I/O.
        wv.loadHTMLString(Self.captureHTML, baseURL: URL(string: "https://localhost/")!)
    }

    private func triggerJSStart() {
        pendingStart = false
        let prefArgs = preferredJSArguments()
        let preferBuiltIn = (prefArgs.mode == "builtin" || (prefArgs.mode == "auto" && shouldPreferBuiltInMic)) ? "true" : "false"
        let hasExternal = hasExternalAudioInput ? "true" : "false"
        // Return a primitive (0) rather than the async function's Promise object;
        // WKWebView.evaluateJavaScript throws WKErrorJavaScriptResultTypeIsUnsupported
        // if an expression evaluates to a Promise.
        webView?.evaluateJavaScript(
            "if (window.__voxtStart) { window.__voxtStart(\(preferBuiltIn), \(hasExternal), '\(prefArgs.mode)', \(prefArgs.labelLiteral)); } 0;"
        ) { [weak self] _, error in
            if let error {
                Task { @MainActor in
                    self?.failCapture(error.localizedDescription)
                }
            }
        }
    }

    private func triggerJSWarmContext() {
        guard !capturing, !pendingStart else { return }
        webView?.evaluateJavaScript("if (window.__voxtWarmContext) { window.__voxtWarmContext(); } 0;", completionHandler: nil)
    }

    private func startStartupWatchdog() {
        startupWatchdog?.cancel()
        startupWatchdog = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(2500))
            guard let self, !Task.isCancelled, !self.capturing else { return }
            self.failCapture("WebKit microphone did not start in time.")
        }
    }

    /// Guards against iOS WebKit silently attaching a dead/interrupted `AudioContext`
    /// where `getUserMedia` resolves (`started`) yet `onaudioprocess` delivers 0 frames.
    /// Auto-heals once by recreating the WebView/AudioContext before failing fast (~1.5s)
    /// so the user NEVER speaks 20 seconds into a dead microphone.
    private func startAudioFrameWatchdog() {
        audioFrameWatchdog?.cancel()
        audioFrameWatchdog = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(1200))
            guard let self, !Task.isCancelled, self.capturing, !self.receivedAudioFrames, self.totalSpooledBytes == 0 else {
                return
            }
            if !self.hasAutoRetriedStart, let hostView = self.hostView {
                self.hasAutoRetriedStart = true
                self.capturing = false
                self.onDiagnostic?("stage", "watchdog_retry_no_frames")
                // Destroy and recreate the WebView cleanly in case WebContent audio thread wedged.
                if let wv = self.webView {
                    wv.configuration.userContentController.removeScriptMessageHandler(forName: Self.handlerName)
                    wv.navigationDelegate = nil
                    wv.uiDelegate = nil
                    wv.removeFromSuperview()
                }
                self.webView = nil
                self.pageLoaded = false
                self.ensureWebView(in: hostView)
                self.pendingStart = true
                self.startStartupWatchdog()
            } else {
                self.failCapture("Microphone stream delivered no audio frames.")
            }
        }
    }

    private func failCapture(_ reason: String) {
        startupWatchdog?.cancel()
        startupWatchdog = nil
        audioFrameWatchdog?.cancel()
        audioFrameWatchdog = nil
        startedCallbackFallbackTask?.cancel()
        startedCallbackFallbackTask = nil
        didFireStartedCallback = false
        stopWatchdog?.cancel()
        stopWatchdog = nil
        pendingStart = false
        capturing = false
        receivedAudioFrames = false
        let failure = onFailure
        let audioCB = onAudio
        onLevel = nil
        onChunk = nil
        onInputDevice = nil
        onStarted = nil
        onFailure = nil
        onAudio = nil
        if totalSpooledBytes >= Self.minimumRescuablePCMBytes {
            // Preserve >= 0.5 s of spooled audio on disk so caller/recovery can rescue it!
            let remaining = stagingBuffer
            stagingBuffer.removeAll(keepingCapacity: false)
            diskSpool.flushOnly(trailing: remaining, mirrorTo: sharedChannel)
        } else {
            stagingBuffer.removeAll(keepingCapacity: false)
            totalSpooledBytes = 0
            diskSpool.clear()
        }
        webView?.evaluateJavaScript("if (window.__voxtCancel) { window.__voxtCancel(); } 0;", completionHandler: nil)
        if let audioCB {
            audioCB(.failure(CaptureError.unavailable(reason)))
        } else {
            failure?(reason)
        }
    }

    private func appendToSpool(_ pcm: Data) {
        guard !pcm.isEmpty else { return }
        stagingBuffer.append(pcm)
        totalSpooledBytes += pcm.count
        if stagingBuffer.count >= Self.stagingFlushThreshold {
            flushStagingBufferAsync()
        }
    }

    private func flushStagingBufferAsync() {
        guard !stagingBuffer.isEmpty else { return }
        let batch = stagingBuffer
        stagingBuffer.removeAll(keepingCapacity: true)
        diskSpool.append(batch, mirrorTo: sharedChannel)
    }

    private func finishAudio(_ result: Result<CapturedAudio, Error>) {
        audioFrameWatchdog?.cancel()
        audioFrameWatchdog = nil
        startedCallbackFallbackTask?.cancel()
        startedCallbackFallbackTask = nil
        didFireStartedCallback = false
        stopWatchdog?.cancel()
        stopWatchdog = nil
        capturing = false
        receivedAudioFrames = false
        let cb = onAudio
        onAudio = nil
        onLevel = nil
        onChunk = nil
        onInputDevice = nil
        onStarted = nil
        onFailure = nil
        cb?(result)
    }

    fileprivate func handleScriptMessage(_ message: WKScriptMessage) {
        guard let dict = message.body as? [String: Any],
              let type = dict["type"] as? String else { return }
        switch type {
        case "started":
            capturing = true
            if firstFrameDelayMs < 0, let started = startRequestedAt {
                let d = started.duration(to: ContinuousClock.now)
                firstFrameDelayMs = Int(d.components.seconds * 1000 + d.components.attoseconds / 1_000_000_000_000_000)
            }
            let micLabel = (dict["micLabel"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let devs = (dict["devs"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let ec = (dict["ec"] as? Bool).map(String.init) ?? "?"
            let ns = (dict["ns"] as? Bool).map(String.init) ?? "?"
            let rate = (dict["rate"] as? Int) ?? Int((dict["rate"] as? Double) ?? 0)
            let trackRate = (dict["trackRate"] as? Int) ?? Int((dict["trackRate"] as? Double) ?? 0)
            let ctxReused = (dict["ctxReused"] as? Bool) ?? false
            let ctxMs = (dict["ctxMs"] as? Int) ?? Int((dict["ctxMs"] as? Double) ?? -1)
            let preEnumMs = (dict["preEnumMs"] as? Int) ?? Int((dict["preEnumMs"] as? Double) ?? -1)
            let gumMs = (dict["gumMs"] as? Int) ?? Int((dict["gumMs"] as? Double) ?? -1)
            let postEnumMs = (dict["postEnumMs"] as? Int) ?? Int((dict["postEnumMs"] as? Double) ?? -1)
            let connectMs = (dict["connectMs"] as? Int) ?? Int((dict["connectMs"] as? Double) ?? -1)
            applyWebKitDevices(from: dict)
            onInputDevice?(micLabel.isEmpty ? nil : micLabel)
            // Delay the ready signal until the first audio frame arrives (with a 1.0 s fallback
            // for silent rooms) so Bluetooth SCO handshakes never tell the user to speak early.
            didFireStartedCallback = false
            startedCallbackFallbackTask?.cancel()
            startedCallbackFallbackTask = Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(1000))
                guard let self, !Task.isCancelled, self.capturing, !self.didFireStartedCallback else { return }
                self.didFireStartedCallback = true
                self.onStarted?()
            }
            let devsSuffix = devs.isEmpty ? "" : " devs=\(devs)"
            let trSuffix = trackRate > 0 ? " trackRate=\(trackRate)" : ""
            onDiagnostic?("stage", "started_ms=\(firstFrameDelayMs) ctxMs=\(ctxMs) preEnumMs=\(preEnumMs) gumMs=\(gumMs) postEnumMs=\(postEnumMs) connectMs=\(connectMs) rate=\(rate)\(trSuffix) ctxReused=\(ctxReused) mic=\(micLabel.isEmpty ? "unknown" : micLabel) ec=\(ec) ns=\(ns)\(devsSuffix)")
            startupWatchdog?.cancel()
            startupWatchdog = nil
            startAudioFrameWatchdog()
        case "level":
            receivedAudioFrames = true
            audioFrameWatchdog?.cancel()
            audioFrameWatchdog = nil
            if let raw = dict["value"] as? Double {
                if !didFireStartedCallback && raw > 0.005 {
                    didFireStartedCallback = true
                    startedCallbackFallbackTask?.cancel()
                    startedCallbackFallbackTask = nil
                    onStarted?()
                }
                onLevel?(Float(max(0, min(1, raw))))
            }
        case "chunk":
            if capturing,
               let b64 = dict["pcmBase64"] as? String,
               !b64.isEmpty,
               let pcm = Data(base64Encoded: b64),
               !pcm.isEmpty {
                receivedAudioFrames = true
                audioFrameWatchdog?.cancel()
                audioFrameWatchdog = nil
                if !didFireStartedCallback && pcm.contains(where: { $0 != 0 }) {
                    didFireStartedCallback = true
                    startedCallbackFallbackTask?.cancel()
                    startedCallbackFallbackTask = nil
                    onStarted?()
                }
                appendToSpool(pcm)
                onChunk?(pcm)
            }
        case "audio":
            let trailingB64 = (dict["trailingPcmBase64"] as? String) ?? ""
            let trailing = trailingB64.isEmpty ? Data() : (Data(base64Encoded: trailingB64) ?? Data())
            if !trailing.isEmpty {
                appendToSpool(trailing)
            }
            let fullPCM: Data
            if totalSpooledBytes >= 9600 {
                fullPCM = currentCapturedPCM
            } else {
                fullPCM = Data()
            }
            stagingBuffer.removeAll(keepingCapacity: false)
            totalSpooledBytes = 0
            diskSpool.clear()
            guard fullPCM.count >= 9600 else {
                finishAudio(.failure(CaptureError.emptyAudio))
                return
            }
            finishAudio(.success(CapturedAudio(fullPCM: fullPCM, trailingPCM: trailing)))
        case "diag":
            let stage = (dict["stage"] as? String) ?? "diag"
            let detail = (dict["detail"] as? String) ?? ""
            if stage == "audio_ctx_interrupted" {
                flushStagingBufferAsync()
            }
            onDiagnostic?(stage, detail)
        case "inputs":
            applyWebKitDevices(from: dict)
        case "switched":
            let micLabel = (dict["micLabel"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let trackRate = (dict["trackRate"] as? Int) ?? Int((dict["trackRate"] as? Double) ?? 0)
            let devs = (dict["devs"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let resolved = micLabel.isEmpty ? nil : micLabel
            applyWebKitDevices(from: dict)
            onInputDevice?(resolved)
            onDiagnostic?("stage", "switched mic=\(resolved ?? "unknown") trackRate=\(trackRate)\(devs.isEmpty ? "" : " devs=\(devs)")")
            let cb = switchCompletion
            switchCompletion = nil
            cb?(.success(resolved))
        case "switch_error":
            let reason = (dict["message"] as? String) ?? "Microphone switch failed"
            onDiagnostic?("stage", "switch_error \(reason)")
            let cb = switchCompletion
            switchCompletion = nil
            cb?(.failure(CaptureError.unavailable(reason)))
        case "error":
            let reason = (dict["message"] as? String) ?? "WebKit capture failed"
            failCapture(reason)
        default:
            break
        }
    }

    private static let captureHTML = """
    <!doctype html>
    <html>
    <head><meta charset="utf-8"></head>
    <body>
    <script>
    (function() {
      const TARGET_RATE = 16000;
      const CHUNK_SAMPLES = 1280; // 80 ms @ 16 kHz for ultra-low-latency streaming (down from 250 ms)
      let isRecording = false;
      let stream = null;
      let ctx = null;
      let ctxInterrupted = false;
      let source = null;
      let processor = null;
      let activeMicLabel = '';
      let activeTrackRate = 0;
      let activeEC = undefined;
      let activeNS = undefined;
      let activeDevs = '';
      let totalSamples = 0;
      let pendingStream = [];
      let pendingSamples = 0;
      let lastLevelAt = 0;
      let screenWakeLock = null;

      function post(msg) {
        try { window.webkit.messageHandlers.voxtAudio.postMessage(msg); } catch (_) {}
      }

      function releaseWakeLock() {
        if (!screenWakeLock) return;
        const wl = screenWakeLock;
        screenWakeLock = null;
        try { wl.release().catch(() => {}); } catch (_) {}
      }

      async function requestWakeLock() {
        releaseWakeLock();
        if (!navigator.wakeLock || typeof navigator.wakeLock.request !== 'function') {
          post({ type: 'diag', stage: 'wakelock', detail: 'unsupported' });
          return;
        }
        try {
          const wl = await navigator.wakeLock.request('screen');
          screenWakeLock = wl;
          wl.onrelease = function() {
            if (screenWakeLock === wl) screenWakeLock = null;
          };
          post({ type: 'diag', stage: 'wakelock', detail: 'granted' });
        } catch (e) {
          const msg = (e && (e.name || e.message)) ? String(e.name || e.message) : 'denied';
          post({ type: 'diag', stage: 'wakelock', detail: 'denied:' + msg });
        }
      }

      function cleanupStreamOnly() {
        isRecording = false;
        releaseWakeLock();
        try { if (processor) { processor.disconnect(); processor.onaudioprocess = null; } } catch (_) {}
        try { if (source) source.disconnect(); } catch (_) {}
        try { if (stream) stream.getTracks().forEach(t => t.stop()); } catch (_) {}
        processor = null; source = null; stream = null;
        activeMicLabel = '';
        activeTrackRate = 0;
        activeEC = undefined;
        activeNS = undefined;
        activeDevs = '';
      }

      function cleanup() {
        cleanupStreamOnly();
        try { if (ctx && ctx.state !== 'closed') ctx.close(); } catch (_) {}
        ctx = null;
        ctxInterrupted = false;
      }

      function makeFreshAudioContext() {
        try { if (ctx && ctx.state !== 'closed') ctx.close(); } catch (_) {}
        const AC = window.AudioContext || window.webkitAudioContext;
        ctx = new AC();
        ctxInterrupted = false;
        ctx.onstatechange = function() {
          if (!ctx) return;
          if (ctx.state === 'interrupted') {
            ctxInterrupted = true;
            if (pendingSamples > 0) {
              const chunkB64 = int16ToBase64(pendingStream, pendingSamples);
              pendingStream = [];
              pendingSamples = 0;
              post({ type: 'chunk', pcmBase64: chunkB64 });
            }
            post({ type: 'diag', stage: 'audio_ctx_interrupted', detail: 'samples=' + totalSamples });
          } else if (ctx.state === 'closed') {
            ctxInterrupted = true;
          }
        };
        return ctx;
      }

      function downsample(input, inRate) {
        if (inRate === TARGET_RATE) {
          const out = new Int16Array(input.length);
          for (let i = 0; i < input.length; i++) {
            const s = Math.max(-1, Math.min(1, input[i]));
            out[i] = Math.round(s * 32767);
          }
          return out;
        }
        const ratio = inRate / TARGET_RATE;
        const outLen = Math.floor(input.length / ratio);
        const out = new Int16Array(outLen);
        let offset = 0;
        for (let i = 0; i < outLen; i++) {
          const next = Math.min(input.length, Math.round((i + 1) * ratio));
          let sum = 0, count = 0;
          for (let j = offset; j < next; j++) { sum += input[j]; count++; }
          const s = count > 0 ? Math.max(-1, Math.min(1, sum / count)) : 0;
          out[i] = Math.round(s * 32767);
          offset = next;
        }
        return out;
      }

      function int16ToBase64(chunks, total) {
        const bytes = new Uint8Array(total * 2);
        let pos = 0;
        for (const c of chunks) {
          const view = new Uint8Array(c.buffer, c.byteOffset, c.byteLength);
          bytes.set(view, pos);
          pos += view.byteLength;
        }
        let binary = '';
        const step = 0x8000;
        for (let i = 0; i < bytes.length; i += step) {
          binary += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
        }
        return btoa(binary);
      }

      function isBuiltInMicLabel(label) {
        return /(iphone|ipad|built[- ]?in)/i.test(String(label || ''));
      }

      function serializeInputs(inputs) {
        return (inputs || [])
          .filter(d => d && d.label && String(d.label).trim().length > 0)
          .slice(0, 12)
          .map(d => ({
            id: String(d.deviceId || ''),
            label: String(d.label).trim(),
            isBuiltIn: isBuiltInMicLabel(d.label)
          }));
      }

      async function listAudioInputs() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
        try {
          const all = await navigator.mediaDevices.enumerateDevices();
          return all.filter(d => d && d.kind === 'audioinput');
        } catch (_) {
          return [];
        }
      }

      let deviceChangeAttached = false;
      function attachDeviceChangeListener() {
        if (deviceChangeAttached || !navigator.mediaDevices || !navigator.mediaDevices.addEventListener) return;
        deviceChangeAttached = true;
        navigator.mediaDevices.addEventListener('devicechange', async function() {
          if (!isRecording) return;
          const inputs = await listAudioInputs();
          post({ type: 'inputs', devices: serializeInputs(inputs) });
        });
      }

      function pickExternalMic(inputs) {
        return inputs.find(d => d.deviceId && d.label && !isBuiltInMicLabel(d.label)) || null;
      }

      const baseAudioConstraints = {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false
      };

      function attachAudioGraph(nextStream) {
        const track = nextStream.getAudioTracks && nextStream.getAudioTracks()[0];
        const trackSettings = (track && track.getSettings) ? (track.getSettings() || {}) : {};
        activeMicLabel = (track && track.label) ? String(track.label) : '';
        activeTrackRate = trackSettings.sampleRate || 0;
        activeEC = trackSettings.echoCancellation;
        activeNS = trackSettings.noiseSuppression;

        stream = nextStream;
        source = ctx.createMediaStreamSource(stream);
        processor = ctx.createScriptProcessor(1024, 1, 1);
        const inRate = ctx.sampleRate || 48000;
        isRecording = true;
        processor.onaudioprocess = function(ev) {
          if (!isRecording) return;
          const data = ev.inputBuffer.getChannelData(0);
          const bufRate = (ev.inputBuffer && ev.inputBuffer.sampleRate) ? ev.inputBuffer.sampleRate : inRate;
          const pcm = downsample(data, bufRate);
          if (pcm.length > 0) {
            totalSamples += pcm.length;
            pendingStream.push(pcm);
            pendingSamples += pcm.length;
            if (pendingSamples >= CHUNK_SAMPLES) {
              const chunkB64 = int16ToBase64(pendingStream, pendingSamples);
              pendingStream = [];
              pendingSamples = 0;
              post({ type: 'chunk', pcmBase64: chunkB64 });
            }
          }
          const now = performance.now();
          if (now - lastLevelAt >= 65) {
            lastLevelAt = now;
            let sumSq = 0;
            for (let i = 0; i < data.length; i++) sumSq += data[i] * data[i];
            const rms = Math.sqrt(sumSq / Math.max(1, data.length));
            const db = 20 * Math.log10(Math.max(rms, 1e-6));
            const norm = Math.max(0, Math.min(1, (db + 50) / 50));
            post({ type: 'level', value: norm });
          }
        };
        source.connect(processor);
        processor.connect(ctx.destination);
      }

      // Zero-mic AudioContext pre-warm: NEVER calls getUserMedia or triggers the orange dot.
      window.__voxtWarmContext = function() {
        if (ctx && ctx.state === 'running' && !ctxInterrupted) return;
        try {
          makeFreshAudioContext();
          if (ctx.state !== 'running') ctx.resume().catch(() => {});
        } catch (_) {}
      };

      function pickPreferredMic(inputs, mode, targetLabel) {
        if (!inputs || !inputs.length) return null;
        if (mode === 'builtin') {
          return inputs.find(d => d.deviceId && isBuiltInMicLabel(d.label)) || null;
        }
        if (mode === 'external') {
          const want = String(targetLabel || '').trim().toLowerCase();
          if (want) {
            const exact = inputs.find(d => d.deviceId && String(d.label || '').trim().toLowerCase() === want);
            if (exact) return exact;
            const partial = inputs.find(d => d.deviceId && String(d.label || '').toLowerCase().includes(want));
            if (partial) return partial;
          }
          return pickExternalMic(inputs);
        }
        return null;
      }

      window.__voxtStart = async function(preferBuiltIn, hasExternalInput, preferredMode, preferredLabel) {
        cleanupStreamOnly();
        totalSamples = 0;
        pendingStream = [];
        pendingSamples = 0;
        lastLevelAt = 0;
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          post({ type: 'error', message: 'getUserMedia unavailable in this WebKit context' });
          return;
        }
        try {
          const mode = preferredMode || 'auto';
          const tCtxStart = performance.now();
          const canReuseCtx = Boolean(ctx && ctx.state === 'running' && !ctxInterrupted);
          let resumePromise = Promise.resolve();
          if (!canReuseCtx) {
            makeFreshAudioContext();
            if (ctx.state !== 'running') {
              resumePromise = ctx.resume().catch(() => {});
            }
          }
          const ctxMs = Math.round(performance.now() - tCtxStart);

          const needsRouteEnumeration = Boolean(preferBuiltIn || hasExternalInput || mode !== 'auto');
          let preEnumMs = 0;
          let initialAudio = baseAudioConstraints;
          // Fast path (plain iPhone mic, auto mode, no A2DP/headset): skip all enumerateDevices() IPC calls.
          if (needsRouteEnumeration) {
            const tPre = performance.now();
            const preInputs = await listAudioInputs();
            preEnumMs = Math.round(performance.now() - tPre);
            const explicitTarget = pickPreferredMic(preInputs, mode, preferredLabel);
            const builtInCandidate = preInputs.find(d => d.deviceId && isBuiltInMicLabel(d.label)) || null;
            const preExternal = pickExternalMic(preInputs);
            if (explicitTarget) {
              initialAudio = Object.assign({}, baseAudioConstraints, { deviceId: { ideal: explicitTarget.deviceId } });
            } else {
              initialAudio = preferBuiltIn
                ? (builtInCandidate
                    ? Object.assign({}, baseAudioConstraints, { deviceId: { ideal: builtInCandidate.deviceId } })
                    : baseAudioConstraints)
                : (preExternal
                    ? Object.assign({}, baseAudioConstraints, { deviceId: { ideal: preExternal.deviceId } })
                    : baseAudioConstraints);
            }
          }

          // Keep echoCancellation/noiseSuppression/autoGainControl FALSE in WKWebView:
          // enabling echoCancellation on iOS WebKit triggers a 2.0 s digital-zero mute,
          // a 1.8 kHz low-pass cutoff that destroys speech consonants, and ~1.5 s Bluetooth HFP lag.
          const tGum = performance.now();
          let nextStream = await navigator.mediaDevices.getUserMedia({
            audio: initialAudio,
            video: false
          });
          const gumMs = Math.round(performance.now() - tGum);

          let postEnumMs = 0;
          let enumeratedDevices = null;
          if (needsRouteEnumeration) {
            const tPost = performance.now();
            const postInputs = await listAudioInputs();
            postEnumMs = Math.round(performance.now() - tPost);
            enumeratedDevices = serializeInputs(postInputs);
            activeDevs = postInputs.map(d => d.label || d.deviceId || '?').slice(0, 6).join(',');
            const initTrack = nextStream.getAudioTracks && nextStream.getAudioTracks()[0];
            const initLabel = (initTrack && initTrack.label) ? String(initTrack.label) : '';
            if (mode === 'builtin' && !isBuiltInMicLabel(initLabel)) {
              const builtIn = postInputs.find(d => d.deviceId && isBuiltInMicLabel(d.label)) || null;
              if (builtIn && builtIn.deviceId) {
                try {
                  const forced = await navigator.mediaDevices.getUserMedia({
                    audio: Object.assign({}, baseAudioConstraints, { deviceId: { exact: builtIn.deviceId } }),
                    video: false
                  });
                  try { nextStream.getTracks().forEach(t => t.stop()); } catch (_) {}
                  nextStream = forced;
                } catch (_) {
                  // Keep the original working stream if WebKit rejects switching routes.
                }
              }
            } else if (mode === 'external') {
              const desired = pickPreferredMic(postInputs, 'external', preferredLabel);
              if (desired && desired.deviceId && String(desired.label || '').trim().toLowerCase() !== initLabel.trim().toLowerCase()) {
                try {
                  const forced = await navigator.mediaDevices.getUserMedia({
                    audio: Object.assign({}, baseAudioConstraints, { deviceId: { exact: desired.deviceId } }),
                    video: false
                  });
                  try { nextStream.getTracks().forEach(t => t.stop()); } catch (_) {}
                  nextStream = forced;
                } catch (_) {
                  // Keep the original working stream if WebKit rejects switching routes.
                }
              }
            } else if (mode === 'auto' && !preferBuiltIn && isBuiltInMicLabel(initLabel)) {
              const ext = pickExternalMic(postInputs);
              if (ext && ext.deviceId) {
                try {
                  const switched = await navigator.mediaDevices.getUserMedia({
                    audio: Object.assign({}, baseAudioConstraints, { deviceId: { exact: ext.deviceId } }),
                    video: false
                  });
                  try { nextStream.getTracks().forEach(t => t.stop()); } catch (_) {}
                  nextStream = switched;
                } catch (_) {
                  // Keep the original working stream if WebKit rejects switching routes.
                }
              }
            }
          }

          const tConn = performance.now();
          await resumePromise;
          if (!ctx || ctx.state !== 'running' || ctxInterrupted) {
            makeFreshAudioContext();
            if (ctx.state !== 'running') {
              await ctx.resume().catch(() => {});
            }
          }
          attachAudioGraph(nextStream);
          const connectMs = Math.round(performance.now() - tConn);

          const inRate = ctx.sampleRate || 48000;
          const startedMsg = {
            type: 'started',
            micLabel: activeMicLabel,
            devs: activeDevs,
            ec: activeEC,
            ns: activeNS,
            rate: inRate,
            trackRate: activeTrackRate,
            ctxReused: canReuseCtx,
            ctxMs: ctxMs,
            preEnumMs: preEnumMs,
            gumMs: gumMs,
            postEnumMs: postEnumMs,
            connectMs: connectMs
          };
          if (enumeratedDevices) {
            startedMsg.devices = enumeratedDevices;
          }
          post(startedMsg);
          attachDeviceChangeListener();

          // If the fast path skipped enumerateDevices() but iOS silently picked a non-built-in
          // mic (e.g. Tesla Hands-Free / AirPods), publish available inputs read-only (never swaps
          // the active stream) so the recording screen surfaces the mic switcher immediately.
          if (!needsRouteEnumeration && activeMicLabel && !isBuiltInMicLabel(activeMicLabel)) {
            window.__voxtListInputs().catch(() => {});
          }

          // Best-effort W3C Screen Wake Lock (iOS 18.4+ ViewService support); never blocks audio start
          // and never creates a hidden <video> element or media player UI.
          requestWakeLock();
        } catch (err) {
          cleanup();
          post({ type: 'error', message: (err && err.message) ? err.message : String(err) });
        }
      };

      // Make-before-break mid-recording microphone hot-swap: opens the new device BEFORE
      // stopping the previous stream so recording and WebSocket PCM streaming never break.
      window.__voxtSwitchInput = async function(mode, targetLabel) {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          post({ type: 'switch_error', message: 'getUserMedia unavailable' });
          return;
        }
        try {
          const inputs = await listAudioInputs();
          const devs = inputs.map(d => d.label || d.deviceId || '?').slice(0, 6).join(',');
          const target = pickPreferredMic(inputs, mode || 'auto', targetLabel || '');
          const audioConstraints = (target && target.deviceId)
            ? Object.assign({}, baseAudioConstraints, { deviceId: { exact: target.deviceId } })
            : baseAudioConstraints;
          const nextStream = await navigator.mediaDevices.getUserMedia({
            audio: audioConstraints,
            video: false
          });
          // Flush any pending buffered audio BEFORE disconnecting or recreating AudioContext
          // on a hardware sample-rate change (e.g. 16 kHz Bluetooth HFP -> 48 kHz built-in mic)
          // so totalSamples and pitch stay continuous across the route swap.
          const oldStream = stream;
          const oldSource = source;
          const oldProcessor = processor;
          const nextTrack = nextStream.getAudioTracks && nextStream.getAudioTracks()[0];
          const nextTrackSettings = (nextTrack && nextTrack.getSettings) ? (nextTrack.getSettings() || {}) : {};
          const nextTrackRate = nextTrackSettings.sampleRate || 0;
          const rateChanged = Boolean(nextTrackRate > 0 && ctx && ctx.sampleRate > 0 && nextTrackRate !== ctx.sampleRate);
          if (pendingSamples > 0 && rateChanged) {
            const chunkB64 = int16ToBase64(pendingStream, pendingSamples);
            pendingStream = [];
            pendingSamples = 0;
            post({ type: 'chunk', pcmBase64: chunkB64 });
          }
          try { if (oldSource) oldSource.disconnect(); } catch (_) {}
          try { if (oldProcessor) { oldProcessor.onaudioprocess = null; oldProcessor.disconnect(); } } catch (_) {}
          if (!ctx || ctx.state !== 'running' || ctxInterrupted || rateChanged) {
            makeFreshAudioContext();
            if (ctx.state !== 'running') {
              await ctx.resume().catch(() => {});
            }
          }
          attachAudioGraph(nextStream);
          try { if (oldStream) oldStream.getTracks().forEach(t => t.stop()); } catch (_) {}
          post({
            type: 'switched',
            micLabel: activeMicLabel,
            trackRate: activeTrackRate,
            devs: devs,
            devices: serializeInputs(inputs)
          });
        } catch (err) {
          post({ type: 'switch_error', message: (err && err.message) ? err.message : String(err) });
        }
      };

      window.__voxtListInputs = async function() {
        const inputs = await listAudioInputs();
        post({ type: 'inputs', devices: serializeInputs(inputs) });
      };

      window.__voxtStop = function() {
        const count = totalSamples;
        const trailing = pendingStream;
        const trailingCount = pendingSamples;
        totalSamples = 0;
        pendingStream = [];
        pendingSamples = 0;
        cleanupStreamOnly();
        const trailingB64 = trailingCount > 0 ? int16ToBase64(trailing, trailingCount) : '';
        post({ type: 'audio', trailingPcmBase64: trailingB64, duration: count / TARGET_RATE });
      };

      window.__voxtCancel = function() {
        totalSamples = 0;
        pendingStream = [];
        pendingSamples = 0;
        cleanupStreamOnly();
      };

      window.__voxtCloseContext = function() {
        cleanup();
      };
    })();
    </script>
    </body>
    </html>
    """
}

extension WebKitAudioCapture: WKNavigationDelegate, WKUIDelegate {
    nonisolated func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        Task { @MainActor in
            self.pageLoaded = true
            self.onDiagnostic?("stage", "page_loaded pendingStart=\(self.pendingStart)")
            if self.pendingStart {
                self.triggerJSStart()
            } else {
                self.triggerJSWarmContext()
            }
        }
    }

    nonisolated func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        Task { @MainActor in
            self.onDiagnostic?("stage", "did_fail \(error.localizedDescription)")
            self.failCapture(error.localizedDescription)
        }
    }

    nonisolated func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        Task { @MainActor in
            self.pageLoaded = false
            self.onDiagnostic?("stage", "webcontent_terminated capturing=\(self.capturing)")
            if self.capturing || self.pendingStart {
                self.failCapture("WebKit audio process terminated.")
            } else {
                // Never auto-reload an idle WKWebView after Jetsam/termination:
                // unbounded respawn loops under keyboard memory pressure freeze the extension.
                self.teardown()
            }
        }
    }

    nonisolated func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        decisionHandler(type == .microphone ? .grant : .deny)
    }
}

/// Breaks the strong retain cycle between `WKUserContentController` and `WebKitAudioCapture`.
private final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
    private weak var target: WebKitAudioCapture?

    init(target: WebKitAudioCapture) {
        self.target = target
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        Task { @MainActor [weak target] in
            target?.handleScriptMessage(message)
        }
    }
}
