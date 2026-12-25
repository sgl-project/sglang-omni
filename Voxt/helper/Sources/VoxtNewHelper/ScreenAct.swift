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
    /// Where keys went then.
    let focus: AXUIElement?
}

/// screen.target and screen.act: a press of a control that the newest look
/// listed; ScreenInput has the other actions. The rules are PressRules', and
/// PressGate decides between a press, a cancel and the user's input.
final class ScreenAct: @unchecked Sendable {
    /// What screen.target found, for one act.
    private struct Aim: Sendable {
        let id: String
        let view: SeenView
        /// The control's place in view.listed.
        let index: Int
        let found: PressFound
        /// Only for a press through Accessibility: a mouse click takes it later, as its pointer colours the control first.
        let before: ScreenBefore?
    }

    let gate: PressGate
    let watch: InputWatch
    let input: ScreenInput
    private let front: FrontApps
    private let changes: ScreenCheck
    /// Where an act runs; a test holds it up.
    let queue = DispatchQueue(label: "voxtnew.screen.act", qos: .userInitiated, attributes: .concurrent)
    private let lock = NSLock()
    private(set) var view: SeenView?
    private var aim: Aim?
    /// Counts the pastes that are no act, twice each: as they begin and end.
    private var pastes = 0

    /// All checks of a request together; one Accessibility call may take AXTree.timeout more.
    static let checkMs = 5000.0
    /// After a slower check, screen.target takes no picture: the user waits for the answer.
    static let slowCheckMs = 500.0
    /// Chromium's hit test settles within 35 ms, and two answers this far apart must agree.
    static let settleMs = 200.0
    static let settleStep: UInt32 = 20_000
    /// An app may answer a press only after the menu it opened closes.
    static let pressTimeout: Float = 2
    // Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one.
    static let hoverSeconds = 0.15
    static let holdSeconds = 0.08

    init(front: FrontApps, textio: TextIO) {
        self.front = front
        changes = ScreenCheck(front: front)
        gate = PressGate(prompt: { ScreenWindow.systemAsks(front: front.cached) })
        watch = InputWatch(out: front.out, gate: gate)
        input = ScreenInput(front: front, textio: textio, gate: gate, watch: watch, changes: changes)
    }

    /// Keeps a new look; the one before and its target are gone. since: pasted
    /// from before the look. false: a paste came meanwhile, and nothing is kept.
    func see(_ seen: SeenView, since: Int) -> Bool {
        lock.withLock {
            guard since == pastes else { return false }
            keep(seen)
            return true
        }
    }

    var pasted: Int { lock.withLock { pastes } }

    /// Runs a paste that is no act, such as a dictation. What was planned on
    /// the look before it, as Return in that field, needs a new look.
    func outdated<T>(by paste: () async throws -> T) async rethrows -> T {
        outdate()
        defer { outdate() }
        return try await paste()
    }

    private func outdate() {
        lock.withLock {
            pastes += 1
            keep(nil)
        }
    }

    /// Needs lock, so that input has the same look.
    private func keep(_ seen: SeenView?) {
        view = seen
        aim = nil
        input.see(seen)
    }

    // MARK: screen.target

    func target(_ p: ScreenTargetParams) async throws -> ScreenTargetResult {
        guard AXIsProcessTrusted() else {
            throw RPCError.denied(PermissionName.accessibility, "Voxt may not use Accessibility")
        }
        let newest = lock.withLock { () -> SeenView? in
            aim = nil
            return view
        }
        input.forget()
        guard p.action == ScreenAction.click else { return try await input.target(p) }
        guard let seen = newest, seen.id == p.view else { return ScreenTargetResult(.anotherView) }
        guard let control = p.control, control >= 1, control <= seen.listed.count else { throw RPCError(Code.badRequest, "No such control in this view") }
        let index = control - 1
        let t0 = monotonicMs()
        let (found, before) = await withCheckedContinuation { (k: CheckedContinuation<(Result<PressFound, ScreenMiss>, ScreenBefore?), Never>) in
            queue.async { [self] in
                let found = check(seen, index, goOn: { monotonicMs() < t0 + Self.checkMs })
                var before: ScreenBefore?
                if case .success(let press) = found, press.via == ScreenVia.ax, monotonicMs() - t0 < Self.slowCheckMs {
                    before = self.before(seen, index)
                }
                k.resume(returning: (found, before))
            }
        }
        let took = ms(monotonicMs() - t0)
        switch found {
        case .failure(let miss):
            front.out.logLine("debug", "screen.target: \(miss.result) in \(took): \(miss.message)")
            return ScreenTargetResult(miss)
        case .success(let press):
            let made = Aim(id: UUID().uuidString, view: seen, index: index, found: press, before: before)
            let kept = lock.withLock { () -> Bool in
                guard view?.id == seen.id else { return false } // a new look came meanwhile
                aim = made
                return true
            }
            guard kept else { return ScreenTargetResult(.anotherView) }
            front.out.logLine("debug", "screen.target: \(press.labels.count) labels, \(press.via), in \(took)")
            return ScreenTargetResult(target: made.id, press)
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
            out.logLine("debug", "screen.act: \(r.result) \(r.reason ?? r.via ?? "") \(r.checked ?? r.change ?? "") in \(ms(monotonicMs() - t0))")
            out.result(job, r)
        }
        let taken = lock.withLock { () -> Aim? in
            guard let found = aim, found.id == p.target else { return nil }
            aim = nil
            return found
        }
        guard let taken else {
            if !input.start(job: job, target: p.target) {
                queue.async { [gate] in gate.finish(job, ScreenActResult(.anotherView)) }
            }
            return
        }
        queue.async { [self] in
            gate.finish(job, press(job, taken))
        }
    }

    /// Presses what aim names, and says whether it changed the screen. A
    /// cancelled job was answered already: then the gate drops this result,
    /// and nothing more is posted.
    private func press(_ job: String, _ aim: Aim) -> ScreenActResult {
        func checked() -> Result<PressFound, ScreenMiss> {
            guard watch.alive else { return .failure(.notWatching) }
            let deadline = monotonicMs() + Self.checkMs
            let found = check(aim.view, aim.index, goOn: { [gate] in gate.stopped(job) == nil && monotonicMs() < deadline })
            if case .success(let press) = found,
               !PressRules.judged(press.labels, by: aim.found.labels) || !PressRules.judged(press.presses, by: aim.found.presses) { return .failure(.relabelled) }
            return found
        }
        // Every sample is older than the check that allows the press, never newer.
        var before = aim.before
        if aim.found.via == ScreenVia.ax {
            before = ChangeRules.newest(before, taken: \.taken, now: monotonicMs()) { self.before(aim.view, aim.index) }
        }
        switch checked() {
        case .failure(let miss):
            return ScreenActResult(miss)
        case .success(let found) where found.via == ScreenVia.ax:
            let r = pressAX(job, aim.view.listed[aim.index].element)
            return settled(job, aim, r, at: monotonicMs(), since: before, near: found.point)
        case .success(let found):
            guard let move = Self.mouse(.mouseMoved, found.point) else { return ScreenActResult(.noEvent) }
            if let why = gate.post(job, event: { move.post(tap: .cghidEventTap) }) { return why }
            Thread.sleep(forTimeInterval: Self.hoverSeconds)
            before = self.before(aim.view, aim.index)
        }
        // The hover can have changed what is there.
        switch checked() {
        case .failure(let miss):
            return ScreenActResult(miss)
        case .success(let found):
            // What is there now takes a press of its own, which the click would land on.
            guard found.via == ScreenVia.mouse else { return ScreenActResult(.relabelled) }
            let r = click(job, found.point, hide: aim.view.hide)
            return settled(job, aim, r, at: monotonicMs(), since: before, near: found.point)
        }
    }

    private func before(_ seen: SeenView, _ index: Int) -> ScreenBefore {
        changes.before(seen.target, hide: seen.hide, element: seen.listed[index].element)
    }

    /// r with the change that the press made, for which nothing is held any more.
    /// A stop or the user's input ends the comparison: what changes then may be
    /// the user's, and so may the focus.
    private func settled(_ job: String, _ aim: Aim, _ r: ScreenActResult, at time: Double, since before: ScreenBefore?, near: CGPoint) -> ScreenActResult {
        if r.result == ScreenOutcome.done { gate.deliver(job, r) }
        let r = r.compared {
            before.flatMap { changes.change(since: $0, near: near, goOn: { gate.stopped(job) == nil }) }
        }
        guard r.via != nil, gate.stopped(job) == nil else { return r }
        input.clicked(aim.found.field ? aim.view.listed[aim.index].element : nil, at: time)
        return r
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
        gate.letGo(job)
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

    /// Whether and how the control can be pressed now. goOn is asked before
    /// each read, so that a stopped act ends soon.
    private func check(_ seen: SeenView, _ index: Int, goOn: @escaping () -> Bool) -> Result<PressFound, ScreenMiss> {
        let there = front.comes({ $0 == seen.target.pid }, goOn: goOn)
        if ScreenWindow.systemAsks(front: front.cached) { return .failure(.systemPrompt) }
        guard there, changes.inFront(seen.target) else { return .failure(.anotherView) }
        let reader = PressReader(goOn: goOn)
        let tree = AXTree(read: { reader.attribute($0, $1) })
        let chromium = front.chromium(seen.target.pid)
        let found = PressRules.find(seen.listed[index], in: tree, display: seen.target.display, chromium: chromium, hit: { point in
            guard chromium else { return reader.hit(point) }
            let deadline = monotonicMs() + Self.settleMs
            return PressRules.settled(in: tree, hit: { reader.hit(point) }, wait: {
                usleep(Self.settleStep)
                return !reader.unanswered && monotonicMs() < deadline
            })
        })
        // What was not read can neither be trusted nor judged by the app.
        return reader.unanswered ? .failure(.unanswered) : found
    }
}

/// Reads for one check: it stops when goOn says so, and remembers that an
/// app did not answer, which AXTree alone takes for "no value".
final class PressReader {
    private let goOn: () -> Bool
    private(set) var unanswered = false

    init(goOn: @escaping () -> Bool) { self.goOn = goOn }

    func attribute(_ e: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return ask { AXUIElementCopyAttributeValue(e, name as CFString, &value) } ? value : nil
    }

    /// What the user would click at a point, whichever app it belongs to.
    func hit(_ point: CGPoint) -> AXUIElement? {
        guard let system = AXTree.timed(AXUIElementCreateSystemWide()) else { return nil }
        var found: AXUIElement?
        return ask { AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &found) } ? AXTree.timed(found) : nil
    }

    /// Whether call got an answer with a value.
    func ask(_ call: () -> AXError) -> Bool {
        guard goOn() else {
            unanswered = true
            return false
        }
        let t0 = monotonicMs()
        let error = call()
        // Some elements answer cannotComplete at once for what they lack.
        if error == .cannotComplete, monotonicMs() - t0 >= Double(AXTree.timeout) * 900 { unanswered = true }
        return error == .success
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

    func url(_ e: AXUIElement) -> String? { Browser.address(read(e, kAXURLAttribute)) }
}
