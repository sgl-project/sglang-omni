import ApplicationServices
import CoreGraphics
import Foundation
@preconcurrency import ScreenCaptureKit
import VoxtNewHelperKit

/// The screen before an act, which never leaves the helper. (Unchecked: an AXUIElement may be used from any thread.)
struct ScreenBefore: @unchecked Sendable {
    fileprivate let target: ScreenTarget
    fileprivate let element: AXUIElement?
    fileprivate let camera: ScreenCamera?
    fileprivate let sample: ScreenSample<AXUIElement>
    let taken: Double
}

/// Whether an act changed the screen: before() ahead of it, change() after
/// it. The rules are ChangeRules'. Both block, for a thread of a dispatch queue.
struct ScreenCheck: Sendable {
    let front: FrontApps

    static let cameraMs = 500.0
    static let stateMs = 250.0
    /// What one sample may take although the time for the change is over.
    static let graceMs = 100.0

    /// element: the control that the act is for, if any. hide: Voxt's process.
    func before(_ target: ScreenTarget, hide: Int, element: AXUIElement?) -> ScreenBefore {
        let taken = monotonicMs()
        var camera: ScreenCamera?
        let sample = ChangeRules.before(inFront: { inFront(target) }) {
            camera = ScreenCamera(target, hiding: pid_t(hide), within: Self.cameraMs)
            let picture = camera?.shoot(within: taken + Self.cameraMs - monotonicMs())
            return ScreenSample(state: state(target, element, pressed: false, since: nil, within: Self.stateMs), picture: picture)
        }
        return ScreenBefore(target: target, element: element, camera: camera, sample: sample, taken: taken)
    }

    /// Whether the app of target is in front, with the same window at the same place.
    func inFront(_ target: ScreenTarget) -> Bool {
        front.cached?.pid == target.pid && ScreenLook.target(pid: target.pid) == target
    }

    /// What changed since before, looked for during about limitMs. nil: not known, or goOn ended it.
    func change(since before: ScreenBefore, near point: CGPoint?, within limitMs: Double = ChangeRules.clickMs,
                goOn: () -> Bool) -> ScreenChange? {
        let area = ChangeArea(display: before.target.display, window: before.target.bounds, point: point)
        let end = monotonicMs() + limitMs
        return ChangeRules.watch(from: before.sample, in: area, limitMs: limitMs, same: { CFEqual($0, $1) }, now: monotonicMs, goOn: goOn) {
            usleep(10_000)
            func left() -> Double { max(Self.graceMs, end - monotonicMs()) }
            let picture = before.camera?.shoot(within: left())
            return ScreenSample(state: state(before.target, before.element, pressed: point != nil, since: before.sample.state?.focus, within: left()), picture: picture)
        }
    }

    /// nil when the app did not answer in time, or its window is between two places. pressed: a press of element was the
    /// act, and no key, for which a focus that leaves a field is a change. since: what had the focus before.
    private func state(_ target: ScreenTarget, _ element: AXUIElement?, pressed: Bool, since old: AXUIElement?, within ms: Double) -> ScreenState<AXUIElement>? {
        let deadline = monotonicMs() + ms
        let reader = PressReader(goOn: { monotonicMs() < deadline })
        let tree = AXTree(read: { reader.attribute($0, $1) })
        guard let pid = front.cached?.pid, let shown = ScreenLook.target(pid: target.pid) else { return nil }
        let app = AXTree.app(pid_t(target.pid))
        let window = AXTree.timed(Browser.element(reader.attribute(app, kAXFocusedWindowAttribute)))
        let focus = Browser.element(reader.attribute(app, kAXFocusedUIElementAttribute))
        var follows = false
        // Asked only of a focus that moved, as it can read every element around the control.
        if pressed, let focus, let element, old.map({ !CFEqual($0, focus) }) ?? true {
            follows = ChangeRules.takesFocus(focus, pressed: element, in: tree)
        }
        let state = ScreenState(
            control: element.flatMap { ControlState($0, value: Self.text(reader.attribute($0, kAXValueAttribute)), in: tree) },
            focus: focus, focusFollows: follows,
            title: window.flatMap { tree.string($0, kAXTitleAttribute) },
            window: pid == target.pid ? shown.id : "\(pid)")
        return reader.unanswered ? nil : state
    }

    private static func text(_ value: CFTypeRef?) -> String? {
        (value as? String) ?? (value as? NSAttributedString)?.string ?? (value as? NSNumber)?.stringValue
    }
}

/// Pictures of one display to compare, without the windows of one process.
private struct ScreenCamera: @unchecked Sendable {
    private let filter: SCContentFilter
    private let config: SCStreamConfiguration

    /// nil without the permission, or when macOS did not answer in time.
    init?(_ target: ScreenTarget, hiding hidden: pid_t, within ms: Double) {
        guard CGPreflightScreenCaptureAccess() else { return nil }
        let id = target.displayID
        let made = waitFor(ms) { () -> Filter? in
            // Off screen too: Voxt can show its first window during the act.
            let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false)
            guard let display = content.displays.first(where: { $0.displayID == id }) else { return nil }
            let apps = content.applications.filter { $0.processID == hidden }
            return Filter(filter: SCContentFilter(display: display, excludingApplications: apps, exceptingWindows: []))
        }
        guard let filter = made??.filter else { return nil }
        self.filter = filter
        config = SCStreamConfiguration()
        let size = ChangeRules.pictureSize(target.display)
        config.width = size.width
        config.height = size.height
        config.showsCursor = false
    }

    private struct Filter: @unchecked Sendable { let filter: SCContentFilter }

    func shoot(within ms: Double) -> GreyPicture? {
        let taken = waitFor(ms) { [self] in
            GreyPicture(try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config))
        }
        return taken ?? nil
    }
}

/// Blocks for what work returns; nil when it throws or takes longer than ms.
/// Never on a cooperative thread, which work needs.
func waitFor<T: Sendable>(_ ms: Double, _ work: @escaping @Sendable () async throws -> T) -> T? {
    let answer = Answer<T>()
    Task.detached(priority: .userInitiated) {
        answer.set(try? await work())
    }
    return answer.wait(ms)
}

private final class Answer<T: Sendable>: @unchecked Sendable {
    private let done = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var value: T?

    func set(_ new: T?) {
        lock.withLock { value = new }
        done.signal()
    }

    func wait(_ ms: Double) -> T? {
        guard done.wait(timeout: .now() + .microseconds(Int(max(0, ms) * 1000))) == .success else { return nil }
        return lock.withLock { value }
    }
}
