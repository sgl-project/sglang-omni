import AppKit
import ApplicationServices
import VoxtNewHelperKit
import Foundation

/// The app in front, kept from NSWorkspace's activation notifications, so
/// any thread reads it without a hop to the main thread (the hotkey tap's
/// context snapshot, textio): app.activated tells the app of each change.
///
/// As an app comes to the front, an Electron app or one of the bundle ids
/// app.configure names (the app's Chromium browsers) gets
/// AXManualAccessibility (AXEnhancedUserInterface when rejected), once per process (Chromium builds a page's
/// accessibility tree only when asked, and only a moment later: set at
/// activation, the tree is there when a shortcut reads the selection or
/// the tab's address). browser.url sets it too when it finds no web area.
final class FrontApps: @unchecked Sendable {
    let out: Writer
    private let lock = NSLock()
    private var app: App?
    private var started = false
    private var electron: [String: Bool] = [:] // bundle path → is Electron
    let manual = ManualAccessibility()
    private let accessibilityLock = NSLock()
    // Only attributes read as false before our request are ours to restore.
    private var enhanced: [Int: String] = [:]
    private let queue = DispatchQueue(label: "voxtnew.front", qos: .userInitiated)

    init(out: Writer) { self.out = out }

    /// Starts watching (once; on the main thread's run loop).
    func start() {
        let first = lock.withLock { () -> Bool in
            defer { started = true }
            return !started
        }
        guard first else { return }
        DispatchQueue.main.async { [self] in
            if let a = NSWorkspace.shared.frontmostApplication {
                lock.withLock { app = Self.describe(a) }
            }
            NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didActivateApplicationNotification,
                                                              object: nil, queue: nil) { [weak self] n in
                guard let self, let a = n.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
                self.activated(a)
            }
            NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didTerminateApplicationNotification,
                                                              object: nil, queue: nil) { [weak self] n in
                guard let self, let a = n.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
                self.forgetAccessibility(pid: Int(a.processIdentifier))
            }
        }
    }

    /// app.configure: the bundle ids that get accessibility activation besides
    /// Electron apps. The app in front gets it now when it is one of them
    /// (it came to the front before the list did).
    func configure(_ p: AppConfigureParams) {
        accessibilityLock.withLock { manual.configure(p.manualAccessibility ?? []) }
        queue.async { [self] in
            releaseUnusedAccessibility()
            guard let cur = cached, manual.listed(cur.bundleId) else { return }
            if AXIsProcessTrusted(), manual.claim(pid: cur.pid, .activation) {
                setManualAccessibility(pid: pid_t(cur.pid), bundleId: cur.bundleId, why: "in front")
            }
        }
    }

    /// Electron accepts the manual attribute; Chrome needs the enhanced one.
    @discardableResult
    func setManualAccessibility(pid: pid_t, bundleId: String?, why: String,
                                set: (AXUIElement, CFString, CFTypeRef) -> AXError = AXUIElementSetAttributeValue,
                                read: (AXUIElement, CFString, UnsafeMutablePointer<CFTypeRef?>) -> AXError = AXUIElementCopyAttributeValue) -> Bool {
        accessibilityLock.lock()
        defer { accessibilityLock.unlock() }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.3)
        var name = "AXManualAccessibility"
        var r = set(app, name as CFString, kCFBooleanTrue)
        if r != .success {
            guard manual.listed(bundleId) else {
                manual.forget(pid: Int(pid)) // a stale URL read after app.configure removed it
                return false
            }
            name = "AXEnhancedUserInterface"
            var prior: CFTypeRef?
            let known = read(app, name as CFString, &prior) == .success
            if known, prior as? Bool == false, let bundleId, manual.listed(bundleId) {
                enhanced[Int(pid)] = bundleId
            }
            r = set(app, name as CFString, kCFBooleanTrue)
        }
        let what = "\(name) on \(bundleId ?? "?") (pid \(pid), \(why))"
        // Chrome forwards to NSApplication after enabling AX, which may still return an error.
        out.logLine("debug", what + ": requested (\(r.rawValue))")
        return r == .success
    }

    /// app.configure no longer needs this browser's tree. Leave an attribute
    /// that was already on (or unreadable) alone: another assistive app may own it.
    func releaseUnusedAccessibility(set: (AXUIElement, CFString, CFTypeRef) -> AXError = AXUIElementSetAttributeValue) {
        accessibilityLock.lock()
        defer { accessibilityLock.unlock() }
        for (pid, bundle) in enhanced where !manual.listed(bundle) {
            let app = AXUIElementCreateApplication(pid_t(pid))
            AXUIElementSetMessagingTimeout(app, 0.3)
            let result = set(app, "AXEnhancedUserInterface" as CFString, kCFBooleanFalse)
            out.logLine("debug", "AXEnhancedUserInterface off \(bundle) (pid \(pid)): requested (\(result.rawValue))")
            enhanced.removeValue(forKey: pid)
            manual.forget(pid: pid) // a later microphone use may activate the tree again
        }
    }

    /// Before an exit: a later helper would take what is still on for another app's.
    func releaseAllAccessibility(set: (AXUIElement, CFString, CFTypeRef) -> AXError = AXUIElementSetAttributeValue) {
        manual.configure([])
        releaseUnusedAccessibility(set: set)
    }

    private func forgetAccessibility(pid: Int) {
        accessibilityLock.withLock { _ = enhanced.removeValue(forKey: pid) }
        manual.forget(pid: pid)
    }

    static func describe(_ a: NSRunningApplication) -> App {
        App(pid: Int(a.processIdentifier), bundleId: a.bundleIdentifier, name: a.localizedName)
    }

    private func activated(_ a: NSRunningApplication) {
        let desc = Self.describe(a)
        lock.withLock { app = desc }
        out.notify(Method.appActivated, desc)
        let bundle = a.bundleURL
        queue.async { [self] in
            let electron = bundle.map(isElectron) ?? false
            guard manual.wants(bundleId: desc.bundleId, electron: electron), AXIsProcessTrusted(),
                  manual.claim(pid: desc.pid, .activation) else { return }
            setManualAccessibility(pid: a.processIdentifier, bundleId: desc.bundleId, why: electron ? "Electron" : "activated")
        }
    }

    /// Whether pid draws web pages itself, as Chromium does.
    func chromium(_ pid: Int) -> Bool {
        let app = NSRunningApplication(processIdentifier: pid_t(pid))
        return manual.wants(bundleId: app?.bundleIdentifier, electron: app?.bundleURL.map(isElectron) ?? false)
    }

    func isElectron(_ bundle: URL) -> Bool {
        let key = bundle.path
        if let known = lock.withLock({ electron[key] }) { return known }
        let is_ = FileManager.default.fileExists(atPath: bundle.appendingPathComponent("Contents/Frameworks/Electron Framework.framework").path)
        lock.withLock { electron[key] = is_ }
        return is_
    }

    /// Whether the focused editor has an IME composition in progress. The
    /// hotkey tap asks only after a shortcut matched, with a short timeout.
    func hasMarkedText() -> Bool {
        let system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, 0.05)
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute as CFString, &ref) == .success, let ref,
              CFGetTypeID(ref) == AXUIElementGetTypeID() else { return false }
        let element = ref as! AXUIElement
        AXUIElementSetMessagingTimeout(element, 0.05)
        for attribute in ["AXTextInputMarkedRange", "AXTextInputMarkedTextMarkerRange"] {
            var marked: CFTypeRef?
            if AXUIElementCopyAttributeValue(element, attribute as CFString, &marked) == .success, marked != nil { return true }
        }
        return false
    }

    /// The app in front now: the cache, else NSWorkspace (on the main thread).
    func current() async -> App {
        if let a = cached { return a }
        return await onMain { NSWorkspace.shared.frontmostApplication.map(FrontApps.describe) ?? App(pid: 0, bundleId: nil, name: nil) }
    }

    /// The app in front as last reported, from any thread.
    var cached: App? { lock.withLock { app } }

    /// Voxt brings an app back right before it asks for the screen, and the
    /// notification can come here later than Voxt knows of it.
    static let lateMs = 200.0
    static let lateStep: UInt32 = 5_000

    /// Whether the app in front is wanted, or such an app comes within lateMs. goOn false ends the wait. Blocks.
    func comes(_ wanted: (Int?) -> Bool, goOn: () -> Bool = { true }) -> Bool {
        Self.comes(wanted, now: { cached?.pid }, goOn: goOn)
    }

    static func comes(_ wanted: (Int?) -> Bool, now: () -> Int?, goOn: () -> Bool) -> Bool {
        let deadline = monotonicMs() + lateMs
        while !wanted(now()) {
            guard goOn(), monotonicMs() < deadline else { return false }
            usleep(lateStep)
        }
        return true
    }
}
