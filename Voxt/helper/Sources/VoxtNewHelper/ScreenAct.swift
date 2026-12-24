import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// The newest look, as a press needs it. It never leaves the helper.
/// (Unchecked: an AXUIElement may be used from any thread.)
struct SeenView: @unchecked Sendable {
    let id: String
    let target: ScreenTarget
    /// Voxt's process.
    let hide: Int
    let listed: [ListedControl<AXUIElement>]
}

/// screen.target and screen.act: a press of a control that the newest look
/// listed. The rules are PressRules', and PressGate decides between a
/// press, a cancel and the user's input.
final class ScreenAct: @unchecked Sendable {
    /// What screen.target found, for one act.
    private struct Aim: Sendable {
        let id: String
        let view: SeenView
        /// The control's place in view.listed.
        let index: Int
        let labels: [String]
    }

    let gate = PressGate()
    let watch: InputWatch
    private let front: FrontApps
    private let queue = DispatchQueue(label: "voxtnew.screen.act", qos: .userInitiated, attributes: .concurrent)
    private let lock = NSLock()
    private var view: SeenView?
    private var aim: Aim?

    /// All checks of a request together; one Accessibility call may take AXTree.timeout more.
    static let checkMs = 5000.0
    /// Voxt brings the app back right before a request, and the helper can hear of that later than Voxt.
    static let frontMs = 200.0
    static let frontStep: UInt32 = 5_000
    /// Chromium's hit test settles within 35 ms, and two answers this far apart must agree.
    static let settleMs = 200.0
    static let settleStep: UInt32 = 20_000
    /// An app may answer a press only after the menu it opened closes.
    static let pressTimeout: Float = 2
    // Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one.
    static let hoverSeconds = 0.15
    static let holdSeconds = 0.08

    init(front: FrontApps) {
        self.front = front
        watch = InputWatch(out: front.out, gate: gate)
    }

    /// Keeps a new look; the one before and its target are gone.
    func see(_ seen: SeenView) {
        lock.withLock {
            view = seen
            aim = nil
        }
    }

    // MARK: screen.target

    func target(_ p: ScreenTargetParams) async throws -> ScreenTargetResult {
        guard AXIsProcessTrusted() else {
            throw RPCError.denied(PermissionName.accessibility, "Voxt may not use Accessibility")
        }
        guard p.action == ScreenAction.click else { throw RPCError(Code.badRequest, "Unknown action") }
        let newest = lock.withLock { () -> SeenView? in
            aim = nil
            return view
        }
        guard let seen = newest, seen.id == p.view else { return ScreenTargetResult(.anotherView) }
        guard p.control >= 1, p.control <= seen.listed.count else { throw RPCError(Code.badRequest, "No such control in this view") }
        let index = p.control - 1
        let t0 = monotonicMs()
        let found = await withCheckedContinuation { (k: CheckedContinuation<Result<PressFound, ScreenMiss>, Never>) in
            queue.async { [self] in
                k.resume(returning: check(seen, index, goOn: { monotonicMs() < t0 + Self.checkMs }))
            }
        }
        let took = ms(monotonicMs() - t0)
        switch found {
        case .failure(let miss):
            front.out.logLine("debug", "screen.target: \(miss.result) in \(took): \(miss.message)")
            return ScreenTargetResult(miss)
        case .success(let press):
            let made = Aim(id: UUID().uuidString, view: seen, index: index, labels: press.labels)
            let kept = lock.withLock { () -> Bool in
                guard view?.id == seen.id else { return false } // a new look came meanwhile
                aim = made
                return true
            }
            guard kept else { return ScreenTargetResult(.anotherView) }
            front.out.logLine("debug", "screen.target: \(press.labels.count) labels, \(press.via), in \(took)")
            return ScreenTargetResult(target: made.id, labels: made.labels)
        }
    }

    // MARK: screen.act

    /// Registers the job before it returns, on the reader thread; the job
    /// answers itself.
    func start(job: String, _ p: ScreenActParams) throws {
        guard watch.alive else { throw RPCError(Code.badRequest, "screen.act needs screen.watch on") }
        let out = front.out
        let t0 = monotonicMs()
        try gate.begin(job) { r in
            out.logLine("debug", "screen.act: \(r.result) \(r.reason ?? r.via ?? "") in \(ms(monotonicMs() - t0))")
            out.result(job, r)
        }
        let taken = lock.withLock { () -> Aim? in
            guard let found = aim, found.id == p.target else { return nil }
            aim = nil
            return found
        }
        guard let taken else { return gate.finish(job, ScreenActResult(.anotherView)) }
        queue.async { [self] in
            gate.finish(job, press(job, taken))
        }
    }

    /// Presses what aim names. A cancelled job was answered already: then
    /// the gate drops this result, and nothing more is posted.
    private func press(_ job: String, _ aim: Aim) -> ScreenActResult {
        let deadline = monotonicMs() + Self.checkMs
        func checked() -> Result<PressFound, ScreenMiss> {
            guard watch.alive else { return .failure(.notWatching) }
            let found = check(aim.view, aim.index, goOn: { [gate] in gate.stopped(job) == nil && monotonicMs() < deadline })
            if case .success(let press) = found, !PressRules.judged(press.labels, by: aim.labels) { return .failure(.relabelled) }
            return found
        }
        switch checked() {
        case .failure(let miss):
            return ScreenActResult(miss)
        case .success(let found) where found.via == ScreenVia.ax:
            return pressAX(job, aim.view.listed[aim.index].element)
        case .success(let found):
            guard let move = Self.mouse(.mouseMoved, found.point) else { return ScreenActResult(.noEvent) }
            if let why = gate.post(job, event: { move.post(tap: .cghidEventTap) }) { return why }
            Thread.sleep(forTimeInterval: Self.hoverSeconds)
        }
        // The hover can have changed what is there.
        switch checked() {
        case .failure(let miss):
            return ScreenActResult(miss)
        case .success(let found):
            return click(job, found.point, hide: aim.view.hide)
        }
    }

    private func pressAX(_ job: String, _ element: AXUIElement) -> ScreenActResult {
        AXUIElementSetMessagingTimeout(element, Self.pressTimeout)
        defer { AXUIElementSetMessagingTimeout(element, AXTree.timeout) }
        if let why = gate.post(job, via: ScreenVia.ax, event: {}) { return why }
        let error = AXUIElementPerformAction(element, kAXPressAction as CFString)
        switch error {
        case .success:
            return ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.ax)
        case .apiDisabled, .illegalArgument:
            return ScreenActResult(result: ScreenOutcome.failed, message: "macOS refused the press (\(error.rawValue))")
        default:
            return ScreenActResult(result: ScreenOutcome.unsure, message: "The app did not confirm the press (\(error.rawValue))", via: ScreenVia.ax)
        }
    }

    private func click(_ job: String, _ point: CGPoint, hide: Int) -> ScreenActResult {
        // Without an owner nothing takes the click.
        guard let owner = WindowAt.pid(point), owner != hide else { return ScreenActResult(.covered) }
        guard let down = Self.mouse(.leftMouseDown, point), let up = Self.mouse(.leftMouseUp, point) else { return ScreenActResult(.noEvent) }
        if let why = gate.post(job, via: ScreenVia.mouse, release: { up.post(tap: .cghidEventTap) },
                               event: { down.post(tap: .cghidEventTap) }) { return why }
        Thread.sleep(forTimeInterval: Self.holdSeconds)
        // The gate releases the button as the job ends.
        return ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.mouse)
    }

    private static func mouse(_ type: CGEventType, _ point: CGPoint) -> CGEvent? {
        guard let e = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: point, mouseButton: .left) else { return nil }
        e.flags = []
        e.setIntegerValueField(.eventSourceUserData, value: InjectedEvent.marker)
        if type != .mouseMoved { e.setIntegerValueField(.mouseEventClickState, value: 1) }
        return e
    }

    // MARK: The checks (on the queue)

    /// Whether app pid is in front, or comes there within frontMs. goOn false ends the wait.
    static func comesToFront(_ pid: Int, now front: () -> Int?, goOn: () -> Bool) -> Bool {
        let deadline = monotonicMs() + frontMs
        while front() != pid {
            guard goOn(), monotonicMs() < deadline else { return false }
            usleep(frontStep)
        }
        return true
    }

    /// Whether and how the control can be pressed now. goOn is asked before
    /// each read, so that a stopped act ends soon.
    private func check(_ seen: SeenView, _ index: Int, goOn: @escaping () -> Bool) -> Result<PressFound, ScreenMiss> {
        guard Self.comesToFront(seen.target.pid, now: { front.cached?.pid }, goOn: goOn),
              ScreenLook.target(pid: seen.target.pid) == seen.target else {
            return .failure(.anotherView)
        }
        let reader = PressReader(goOn: goOn)
        let tree = AXTree(read: { reader.attribute($0, $1) })
        let settles = chromium(pid_t(seen.target.pid))
        let found = PressRules.find(seen.listed[index], in: tree, display: seen.target.display, hit: { point in
            guard settles else { return Self.hit(point) }
            let deadline = monotonicMs() + Self.settleMs
            return PressRules.settled(in: tree, hit: { Self.hit(point) }, wait: {
                usleep(Self.settleStep)
                return monotonicMs() < deadline
            })
        })
        // What was not read can neither be trusted nor judged by the app.
        return reader.unanswered ? .failure(.unanswered) : found
    }

    private func chromium(_ pid: pid_t) -> Bool {
        let app = NSRunningApplication(processIdentifier: pid)
        return front.manual.wants(bundleId: app?.bundleIdentifier, electron: app?.bundleURL.map(front.isElectron) ?? false)
    }

    /// What the user would click at a point, whichever app it belongs to.
    private static func hit(_ point: CGPoint) -> AXUIElement? {
        let system = AXTree.timed(AXUIElementCreateSystemWide())
        var found: AXUIElement?
        guard let system, AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &found) == .success else { return nil }
        return AXTree.timed(found)
    }
}

/// Reads for one check: it stops when goOn says so, and remembers that an
/// app did not answer, which AXTree alone takes for "no value".
private final class PressReader {
    private let goOn: () -> Bool
    private(set) var unanswered = false

    init(goOn: @escaping () -> Bool) { self.goOn = goOn }

    func attribute(_ e: AXUIElement, _ name: String) -> CFTypeRef? {
        guard goOn() else {
            unanswered = true
            return nil
        }
        let t0 = monotonicMs()
        var value: CFTypeRef?
        let error = AXUIElementCopyAttributeValue(e, name as CFString, &value)
        // Some elements answer cannotComplete at once for what they lack.
        if error == .cannotComplete, monotonicMs() - t0 >= Double(AXTree.timeout) * 900 { unanswered = true }
        return error == .success ? value : nil
    }
}

extension AXTree: PressTree {
    func parent(_ e: AXUIElement) -> AXUIElement? { Self.timed(Browser.element(read(e, kAXParentAttribute))) }

    func same(_ a: AXUIElement, _ b: AXUIElement) -> Bool { CFEqual(a, b) }

    func actions(_ e: AXUIElement) -> PressActions {
        var names: CFArray?
        switch AXUIElementCopyActionNames(e, &names) {
        case .success: return .names(names as? [String] ?? [])
        case .notImplemented: return .notImplemented
        default: return .unreadable
        }
    }
}
