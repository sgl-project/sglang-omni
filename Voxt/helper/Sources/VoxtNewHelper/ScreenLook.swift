import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// screen.look: a picture of the display that the app in front is on, and
/// the controls of its window, for a model that works on the screen. The
/// rules are ScreenRules'.
final class ScreenLook: @unchecked Sendable {
    /// A look. Its elements stay in the helper: outside it, a control is a
    /// view id and a number. AXUIElement is not Sendable, but thread-safe.
    struct View: @unchecked Sendable {
        let id = UUID().uuidString
        let target: ScreenTarget
        let title: String
        let listed: [ListedControl<AXUIElement>]
        let cut: Bool
        /// Read after the list: Chromium has no focused field before its tree.
        let focus: AXUIElement?
    }

    private let front: FrontApps
    private let queue = DispatchQueue(label: "voxtnew.screen", qos: .userInitiated, attributes: .concurrent)
    private let lock = NSLock()
    private var newest: View?

    init(front: FrontApps) { self.front = front }

    /// Tries while a window slides in, or changes during the look.
    static let tries = 10
    static let slideMs: UInt64 = 100
    /// Chromium builds a page's tree about 2 s after it is asked.
    static let pageMs = 3000.0

    func look(_ p: ScreenLookParams) async throws -> ScreenLookResult {
        guard AXIsProcessTrusted() else {
            throw RPCError.denied(PermissionName.accessibility, "Voxt may not use Accessibility")
        }
        guard CGPreflightScreenCaptureAccess() else {
            throw RPCError.denied(PermissionName.screenRecording, "Voxt may not record the screen")
        }
        for _ in 0..<Self.tries {
            let app = await front.current()
            guard app.pid > 0 else { throw RPCError(Code.internal, "No app is in front") }
            // The list would offer Voxt's own buttons, which the picture leaves out.
            guard app.pid != p.hide else { throw RPCError(Code.internal, "Voxt itself is in front") }
            guard let target = await onQueue({ Self.target(pid: app.pid) }) else {
                try await Task.sleep(nanoseconds: Self.slideMs * 1_000_000)
                continue
            }
            try await pageReady(app)
            let t0 = monotonicMs()
            async let picture = ScreenWindow.display(target, hiding: pid_t(p.hide))
            let view = await onQueue { Self.view(target) }
            let listed = monotonicMs()
            let jpeg = try await picture
            let done = monotonicMs()
            let after = await front.current()
            guard after.pid == app.pid, await onQueue({ Self.target(pid: app.pid) }) == target else { continue }
            guard jpeg.count <= ScreenRules.maxJPEG else { throw RPCError(Code.internal, "The picture of the screen is too large") }
            lock.withLock { newest = view }
            front.out.logLine("debug", "screen.look: \(view.listed.count) controls in \(ms(listed - t0)), with the picture \(ms(done - t0))\(view.cut ? ", cut" : "")")
            let size = target.imageSize
            return ScreenLookResult(view: view.id, window: target.id,
                                    app: ScreenRules.oneLine(app.name ?? "", limit: ScreenRules.maxName), title: view.title,
                                    size: [Double(target.display.width), Double(target.display.height)],
                                    imageSize: [size.width, size.height],
                                    controls: view.listed.map(\.control), cut: view.cut, jpeg: jpeg)
        }
        throw RPCError(Code.internal, "The front window is on no display or keeps changing")
    }

    /// Runs a read off the cooperative threads: each call into an app may
    /// take the messaging timeout.
    private func onQueue<T: Sendable>(_ body: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { k in
            queue.async { k.resume(returning: body()) }
        }
    }

    /// Asks an app for its web page's tree and waits for it, once per
    /// process: until then a browser lists only its own toolbar.
    private func pageReady(_ app: App) async throws {
        guard front.manual.claim(pid: app.pid, .look) else { return }
        let pid = pid_t(app.pid)
        let electron = NSRunningApplication(processIdentifier: pid)?.bundleURL.map(front.isElectron) ?? false
        let waits = front.manual.wants(bundleId: app.bundleId, electron: electron)
        front.setManualAccessibility(pid: pid, bundleId: app.bundleId, why: "screen.look")
        guard waits else { return }
        let deadline = monotonicMs() + Self.pageMs
        while monotonicMs() < deadline {
            if await onQueue({ Self.hasPage(pid: pid) }) { return }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
    }

    // MARK: Reading (on the queue)

    private static func focusedWindow(_ pid: pid_t) -> AXUIElement? {
        AXTree.timed(Browser.element(Browser.attribute(AXTree.app(pid), kAXFocusedWindowAttribute)))
    }

    private static func target(pid: Int) -> ScreenTarget? {
        let focused = focusedWindow(pid_t(pid)).flatMap { AXTree().rect($0) }
        return ScreenTarget(pid: pid, windows: ScreenWindow.windows(pid: pid_t(pid)), focused: focused, displays: displays())
    }

    private static func displays() -> [(id: UInt32, bounds: CGRect)] {
        var ids = [CGDirectDisplayID](repeating: 0, count: 32)
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(32, &ids, &count) == .success else { return [] }
        return ids.prefix(Int(count)).map { (id: $0, bounds: CGDisplayBounds($0)) }
    }

    private static func hasPage(pid: pid_t) -> Bool {
        focusedWindow(pid).map { ScreenRules.hasPage($0, in: AXTree()) } ?? false
    }

    private static func view(_ target: ScreenTarget) -> View {
        let pid = pid_t(target.pid)
        var title = ""
        var listed: [ListedControl<AXUIElement>] = []
        var cut = false
        if let window = focusedWindow(pid) {
            title = ScreenRules.oneLine(AXTree().string(window, kAXTitleAttribute) ?? "", limit: ScreenRules.maxTitle)
            (listed, cut) = ScreenRules.controls(of: window, in: AXTree(), display: target.display, now: monotonicMs)
        }
        let focus = Browser.element(Browser.attribute(AXTree.app(pid), kAXFocusedUIElementAttribute))
        return View(target: target, title: title, listed: listed, cut: cut, focus: focus)
    }
}

/// The live Accessibility tree. The messaging timeout holds for one
/// reference only, so each element gets its own.
struct AXTree: ScreenTree {
    static let timeout: Float = 0.25

    static func timed(_ e: AXUIElement?) -> AXUIElement? {
        if let e { AXUIElementSetMessagingTimeout(e, timeout) }
        return e
    }

    static func app(_ pid: pid_t) -> AXUIElement {
        let e = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(e, timeout)
        return e
    }

    func string(_ e: AXUIElement, _ attribute: String) -> String? {
        let v = Browser.attribute(e, attribute)
        if let s = v as? String { return s }
        return (v as? NSAttributedString)?.string
    }

    func number(_ e: AXUIElement, _ attribute: String) -> Int? {
        (Browser.attribute(e, attribute) as? NSNumber)?.intValue
    }

    func elements(_ e: AXUIElement, _ attribute: String) -> [AXUIElement]? {
        guard let found = Browser.attribute(e, attribute) as? [AXUIElement] else { return nil }
        for child in found { AXUIElementSetMessagingTimeout(child, Self.timeout) }
        return found
    }

    func rect(_ e: AXUIElement) -> CGRect? {
        var origin = CGPoint.zero
        var size = CGSize.zero
        guard let p = Browser.attribute(e, kAXPositionAttribute), CFGetTypeID(p) == AXValueGetTypeID(),
              AXValueGetValue(p as! AXValue, .cgPoint, &origin),
              let s = Browser.attribute(e, kAXSizeAttribute), CFGetTypeID(s) == AXValueGetTypeID(),
              AXValueGetValue(s as! AXValue, .cgSize, &size) else { return nil }
        return CGRect(origin: origin, size: size)
    }
}
