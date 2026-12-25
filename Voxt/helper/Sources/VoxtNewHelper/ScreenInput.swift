import AppKit
import ApplicationServices
import Carbon
import VoxtNewHelperKit

/// screen.target and screen.act for "type", "key" and "open_app". The rules
/// are InputRules.swift's; PressGate decides here too between an
/// event, a cancel and the user's input.
final class ScreenInput: @unchecked Sendable {
    private typealias Trail = FocusTrail<AXUIElement>

    /// What screen.target found, for one act. (Unchecked: an AXUIElement
    /// may be used from any thread.)
    private struct Aim: @unchecked Sendable {
        enum What {
            case type(String)
            case key(String, KeyCombo, ms: Double)
            case open(URL)
        }

        let id = UUID().uuidString
        let what: What
        /// The process that keys go to.
        var pid = 0
        var window: ScreenTarget?
        var focus: AXUIElement?
        /// Which focus it must be; nil: any.
        var trail: Trail?
        /// Of key.
        var found = KeyFound()
    }

    private let front: FrontApps
    private let textio: TextIO
    private let gate: PressGate
    private let watch: InputWatch
    private let changes: ScreenCheck
    private let lock = NSLock()
    // Under lock.
    private var view: SeenView?
    private var trail = Trail(nil)
    private var aim: Aim?

    static let clickSettleMs = 80.0
    static let readBackMs = 500.0
    static let clock = ActClock(now: { monotonicMs() }, sleep: { ms in try? await Task.sleep(for: .milliseconds(ms)) })

    init(front: FrontApps, textio: TextIO, gate: PressGate, watch: InputWatch, changes: ScreenCheck) {
        self.front = front
        self.textio = textio
        self.gate = gate
        self.watch = watch
        self.changes = changes
    }

    func see(_ seen: SeenView?) {
        lock.withLock {
            view = seen
            trail = Trail(seen?.focus)
            aim = nil
        }
    }

    func forget() { lock.withLock { aim = nil } }

    /// Voxt changed something: the next focus in the same window is its own doing.
    /// settled: when the screen has followed.
    func acted(settled: Double) {
        lock.withLock { trail.acted(settled: settled) }
    }

    /// Voxt clicked at time. field: what it clicked, if that is a text field.
    func clicked(_ field: AXUIElement?, at time: Double) {
        lock.withLock { trail.clicked(settled: time + Self.clickSettleMs, field: field) }
    }

    // MARK: screen.target

    func target(_ p: ScreenTargetParams) async throws -> ScreenTargetResult {
        let t0 = monotonicMs()
        let found: Result<Aim, ScreenMiss>
        switch p.action {
        case ScreenAction.type:
            guard let text = p.text, !text.isEmpty else { throw RPCError(Code.badRequest, "type needs a text") }
            found = await aimed(.type(text), p.view)
        case ScreenAction.key:
            guard let key = p.key else { throw RPCError(Code.badRequest, "key needs a key") }
            guard (1...3000).contains(p.ms ?? 1) else { throw RPCError(Code.badRequest, "ms must be 1 to 3000") }
            let combo: KeyCombo
            switch KeyCombo.find(key, layout: await Self.layout()) {
            case .failure(let miss): return ScreenTargetResult(miss)
            case .success(let keys): combo = keys
            }
            let what = Aim.What.key(key, combo, ms: Double(p.ms ?? 0))
            found = p.view.isEmpty ? try await aimed(what, combo, front: p.front) : await aimed(what, p.view)
        case ScreenAction.openApp:
            guard let name = p.name else { throw RPCError(Code.badRequest, "open_app needs a name") }
            if let app = await Self.app(name) {
                found = .success(Aim(what: .open(app)))
            } else {
                found = .failure(.noApp)
            }
        default:
            throw RPCError(Code.badRequest, "Unknown action")
        }
        let took = ms(monotonicMs() - t0)
        switch found {
        case .failure(let miss):
            front.out.logLine("debug", "screen.target \(p.action): \(miss.result) in \(took): \(miss.message)")
            return ScreenTargetResult(miss)
        case .success(let made):
            let kept = lock.withLock { () -> Bool in
                guard p.view.isEmpty || view?.id == p.view else { return false } // a new look came meanwhile
                aim = made
                return true
            }
            guard kept else { return ScreenTargetResult(.anotherView) }
            front.out.logLine("debug", "screen.target \(p.action): \(made.found.labels.count) labels in \(took)")
            if case .key = made.what { return ScreenTargetResult(target: made.id, made.found) }
            return ScreenTargetResult(target: made.id)
        }
    }

    /// For the window and the focus of a look, or what Voxt's own acts since made of the focus.
    private func aimed(_ what: Aim.What, _ id: String) async -> Result<Aim, ScreenMiss> {
        let (newest, before) = lock.withLock { (view, trail) }
        guard let seen = newest, seen.id == id else { return .failure(.anotherView) }
        if let settled = before.settled { await Self.clock.sleep(max(0, settled - monotonicMs())) }
        let made = Aim(what: what, pid: seen.target.pid, window: seen.target, trail: before)
        let end = monotonicMs() + InputAct.focusMs
        while true {
            let found = await ScreenLook.onQueue { [self] in read(made) }
            switch found {
            case .success(let aim):
                if before.mayMove(from: aim.focus, same: Self.same), monotonicMs() < end { break }
                lock.withLock {
                    if view?.id == id { trail.moved(to: aim.focus, read: before) }
                }
                return found
            case .failure(let miss):
                guard before.mayPass(miss), monotonicMs() < end else { return found }
            }
            await Self.clock.sleep(InputAct.focusPollMs)
        }
    }

    /// For a spoken key: the app that the user spoke in.
    private func aimed(_ what: Aim.What, _ combo: KeyCombo, front pid: Int?) async throws -> Result<Aim, ScreenMiss> {
        guard let pid, pid > 0 else { throw RPCError(Code.badRequest, "A key without a view needs front") }
        _ = await ScreenLook.onQueue { [front] in front.comes { $0 == pid } }
        let app = await front.current()
        if await ScreenLook.onQueue({ ScreenWindow.systemAsks(front: app) }) { return .failure(.systemPrompt) }
        guard app.pid == pid else { return .failure(.anotherApp) }
        // Without the page's tree nobody could tell what Return presses.
        if combo.presses { try await ScreenLook.pageReady(app, front) }
        let end = monotonicMs() + InputAct.focusMs
        while true {
            let found = await ScreenLook.onQueue { [self] in read(Aim(what: what, pid: pid, window: ScreenLook.target(pid: pid))) }
            guard found == .voxtFocus, monotonicMs() < end else { return found }
            await Self.clock.sleep(InputAct.focusPollMs)
        }
    }

    // MARK: The checks (on a queue)

    /// Fills in the focus and what a key presses, or says why nothing may be
    /// typed. From then on the focus must be this one.
    private func read(_ aim: Aim) -> Result<Aim, ScreenMiss> {
        let there = front.comes({ $0 == aim.pid })
        // Before the rest: such a dialog has secure input, or the focus.
        if ScreenWindow.systemAsks(front: front.cached) { return .failure(.systemPrompt) }
        guard there, inWindow(aim) else { return .failure(aim.window == nil ? .anotherApp : .anotherView) }
        guard textio.secureInputOwner() == nil else { return .failure(.secure) }
        var aim = aim
        switch Self.focus(pid: aim.pid) {
        case .voxt: return .failure(.voxtFocus)
        case .elsewhere: return .failure(.focusMoved)
        case .unanswered: return .failure(.unanswered)
        case .element(let e):
            if let miss = aim.trail?.refusal(e, within: Self.within, same: Self.same) { return .failure(miss) }
            (aim.focus, aim.trail) = (e, Trail(e))
        }
        let field = aim.focus.map(LiveField.init)
        switch aim.what {
        case .type:
            guard let field else { return .failure(.noField) }
            if let miss = FieldRules.refusal(field, chromium: front.chromium(aim.pid)) { return .failure(miss) }
        case .key(_, let combo, _):
            if let field {
                switch field.string(kAXSubroleAttribute) {
                case .unanswered: return .failure(.unknownField)
                case .value("AXSecureTextField"): return .failure(.secure)
                default: break
                }
            }
            let editable = field.map { FieldRules.isEditable($0) } ?? false
            let window = combo.presses ? LiveField(element: AXTree.app(pid_t(aim.pid))).element(kAXFocusedWindowAttribute) : .missing
            if window == .unanswered { return .failure(.unanswered) }
            let end = monotonicMs() + ScreenAct.checkMs
            let reader = PressReader(goOn: { monotonicMs() < end })
            let tree = AXTree(read: { reader.attribute($0, $1) })
            aim.found = KeyRules.find(combo, focus: aim.focus, window: window.value, editable: editable, in: tree)
            if reader.unanswered { return .failure(.unanswered) }
        case .open:
            break
        }
        return .success(aim)
    }

    /// What is wrong right before an event of aim, or nil.
    private func recheck(_ aim: Aim) -> ScreenMiss? {
        guard watch.alive else { return .notWatching }
        switch read(aim) {
        case .failure(let miss): return miss
        case .success(let now):
            // The app judged the key by these.
            return now.found.judged(by: aim.found) ? nil : .relabelled
        }
    }

    private func inWindow(_ aim: Aim) -> Bool {
        front.cached?.pid == aim.pid && ScreenLook.target(pid: aim.pid) == aim.window
    }

    static func focus(ofApp pid: Int) -> AXUIElement? {
        LiveField(element: AXTree.app(pid_t(pid))).element(kAXFocusedUIElementAttribute).value
    }

    private static func same(_ a: AXUIElement, _ b: AXUIElement) -> Bool { CFEqual(a, b) }

    private static func within(_ e: AXUIElement, _ field: AXUIElement) -> Bool { same(e, field) || PressRules.contains(field, e, in: AXTree()) }

    private static func focus(pid: Int) -> FocusFound<AXUIElement> {
        let own = LiveField(element: AXTree.app(pid_t(pid))).element(kAXFocusedUIElementAttribute)
        // The system-wide focus can fail while the app itself answers.
        let system = AXTree.timed(AXUIElementCreateSystemWide()).flatMap { AXTree.timed(Browser.element(Browser.attribute($0, kAXFocusedUIElementAttribute))) }
        let known = system.map { e in
            var owner: pid_t = 0
            AXUIElementGetPid(e, &owner)
            return (element: e, pid: Int(owner))
        }
        return FocusFound(app: pid, own: own, system: known, voxt: [Int(getpid()), Int(getppid())])
    }

    /// The layout that types now; the one under an input method.
    private static func layout() async -> KeyLayout? {
        await onMain {
            guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
                  let data = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return nil }
            return KeyLayout(data: Unmanaged<CFData>.fromOpaque(data).takeUnretainedValue() as Data)
        }
    }

    private static func app(_ name: String) async -> URL? {
        if let path = AppName.find(name, in: await AppList.list(installed: true).apps)?.path { return URL(fileURLWithPath: path) }
        // Note (Jiaxin Deng): deprecated, but macOS has no other lookup by name; through the runtime, as CI allows no warnings.
        let lookup = NSSelectorFromString("fullPathForApplication:")
        return AppName.lookups(name).lazy.compactMap { NSWorkspace.shared.perform(lookup, with: $0)?.takeUnretainedValue() as? String }
            .first { $0.hasSuffix(".app") }.map { URL(fileURLWithPath: $0) }
    }

    // MARK: screen.act

    /// Runs the act that target names, whose job the gate holds; false: it is not one of these.
    func start(job: String, target: String) -> Bool {
        let taken = lock.withLock { () -> Aim? in
            guard let found = aim, found.id == target else { return nil }
            aim = nil
            return found
        }
        guard let taken else { return false }
        Task { [self] in
            let r: ScreenActResult
            var settle = 0.0
            switch taken.what {
            case .type(let text):
                r = await type(job, taken, text)
                settle = Self.clickSettleMs
            case .key(let name, let combo, let ms):
                r = await press(job, taken, name, ms: ms)
                settle = combo.settleMs
            case .open(let app):
                r = await open(job, app)
            }
            if r.via != nil, gate.stopped(job) == nil { acted(settled: monotonicMs() + settle) }
            gate.finish(job, r)
        }
        return true
    }

    private func ready(_ job: String, _ aim: Aim) async -> ScreenMiss? {
        await InputAct.ready(job, gate, clock: Self.clock) { [self] in await ScreenLook.onQueue { [self] in recheck(aim) } }
    }

    private func press(_ job: String, _ aim: Aim, _ name: String, ms: Double) async -> ScreenActResult {
        // The globe key can change the layout after screen.target.
        let combo: KeyCombo
        switch KeyCombo.find(name, layout: await Self.layout()) {
        case .failure(let miss): return ScreenActResult(miss)
        case .success(let keys): combo = keys
        }
        // The user's Command+V must not paste what was typed just before.
        if combo.flags.contains(.maskCommand) { await textio.clipboard.waitForRestore() }
        // Down then up; a key-up carries no modifiers.
        let events = combo.keys.map { keyEvents(UInt16($0), flags: combo.flags) }
        guard events.allSatisfy({ $0.count == 2 }) else { return ScreenActResult(.noEvent) }
        var before: ScreenBefore?
        let r = await InputAct.press(job, gate, ms: ms, clock: Self.clock,
                                     check: { [self] in await ScreenLook.onQueue { [self] in recheck(aim) } },
                                     before: { [self] in
                                         before = await ScreenLook.onQueue { [self] in
                                             aim.window.map { changes.before($0, hide: Int(getppid()), element: aim.focus) }
                                         }
                                     },
                                     down: { for pair in events { pair[0].post(tap: .cghidEventTap) } },
                                     up: { for pair in events.reversed() { pair[1].post(tap: .cghidEventTap) } },
                                     held: { [self] in
                                         await ScreenLook.onQueue { [self] in
                                             if !watch.alive { return .notWatching }
                                             if !inWindow(aim) { return .anotherView }
                                             return textio.secureInputOwner() == nil ? nil : .secure
                                         }
                                     })
        if r.result == ScreenOutcome.done { gate.deliver(job, r) }
        return await ScreenLook.onQueue { [self, before] in
            r.compared { before.flatMap { changes.change(since: $0, near: nil, goOn: { gate.stopped(job) == nil }) } }
        }
    }

    /// What the check right before ⌘V found.
    private final class Sent: @unchecked Sendable {
        var refused: ScreenActResult?
        var at: Int?
        var wasThere: Bool?
    }

    private func type(_ job: String, _ aim: Aim, _ text: String) async -> ScreenActResult {
        if let miss = await ready(job, aim) { return ScreenActResult(miss) }
        guard let paste = KeyCombo("Command+v", layout: await Self.layout())?.keys.first else { return ScreenActResult(.noKey) }
        let sent = Sent()
        let hook = PasteHook(
            goOn: { [gate] in gate.stopped(job) == nil },
            post: { [self] ours in
                sent.at = selectionStart(aim.focus)
                sent.wasThere = holds(aim.focus, text, at: sent.at)
                if let miss = recheck(aim) {
                    sent.refused = ScreenActResult(miss)
                    return false
                }
                // The checks before took a while, and what is there now would be pasted.
                guard ours() else {
                    sent.refused = ScreenActResult(.clipboardTaken)
                    return false
                }
                sent.refused = gate.post(job, via: ScreenVia.key, event: { postKey(UInt16(paste), flags: .maskCommand) })
                return sent.refused == nil
            }
        )
        let pasted: PasteResult
        do {
            pasted = try await textio.paste(PasteParams(typing: text, verifyMs: Int(Self.readBackMs)), hook: hook)
        } catch {
            return ScreenActResult(result: ScreenOutcome.failed, message: "The text could not be pasted")
        }
        guard pasted.posted else {
            return sent.refused ?? ScreenActResult(result: ScreenOutcome.failed, message: "The clipboard did not take the text")
        }
        let end = monotonicMs() + Self.readBackMs
        var there: Bool?
        while true {
            there = await ScreenLook.onQueue { [self] in holds(aim.focus, text, at: sent.at) }
            guard there != true, gate.stopped(job) == nil, monotonicMs() < end else { break }
            await Self.clock.sleep(25)
        }
        return TypedText.outcome(there: there, wasThere: sent.wasThere, inserted: pasted.check == PasteCheck.inserted)
    }

    private func selectionStart(_ e: AXUIElement?) -> Int? {
        guard let e, let v = Browser.attribute(e, kAXSelectedTextRangeAttribute), CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
        var r = CFRange()
        return AXValueGetValue(v as! AXValue, .cfRange, &r) ? r.location : nil
    }

    private func holds(_ e: AXUIElement?, _ text: String, at: Int?) -> Bool? {
        guard let e else { return nil }
        return TypedText.isAt(at, text, byRange: { textio.string(e, in: $0) }, value: {
            let tree = AXTree()
            guard (tree.number(e, kAXNumberOfCharactersAttribute) ?? 0) <= TypedText.maxValue else { return nil }
            return tree.string(e, kAXValueAttribute)
        })
    }

    private final class Opened: @unchecked Sendable {
        private let lock = NSLock()
        private var result: Result<Int, ScreenMiss>?
        var now: Result<Int, ScreenMiss>? {
            get { lock.withLock { result } }
            set { lock.withLock { result = newValue } }
        }
    }

    private func open(_ job: String, _ app: URL) async -> ScreenActResult {
        guard watch.alive else { return ScreenActResult(.notWatching) }
        let opened = Opened()
        return await InputAct.open(job, gate, clock: Self.clock, start: {
            let how = NSWorkspace.OpenConfiguration()
            how.activates = true
            NSWorkspace.shared.openApplication(at: app, configuration: how) { running, _ in
                opened.now = running.map { .success(Int($0.processIdentifier)) } ?? .failure(.notOpened)
            }
        }, opened: { opened.now }, front: { [self] in front.cached?.pid })
    }
}

private extension Result where Failure == ScreenMiss {
    static func == (a: Self, miss: ScreenMiss) -> Bool {
        if case .failure(let found) = a { return found == miss }
        return false
    }
}

/// The focused element as FieldRules reads it.
private struct LiveField: FieldReader {
    let element: AXUIElement

    private func read<T>(_ name: String, _ cast: (CFTypeRef) -> T?) -> FieldAnswer<T> {
        for _ in 0..<2 {
            var value: CFTypeRef?
            switch AXUIElementCopyAttributeValue(element, name as CFString, &value) {
            case .success: return value.flatMap(cast).map { .value($0) } ?? .missing
            case .noValue, .attributeUnsupported, .notImplemented: return .missing
            case .cannotComplete: continue
            default: return .unanswered
            }
        }
        return .unanswered
    }

    func string(_ attribute: String) -> FieldAnswer<String> { read(attribute) { $0 as? String } }

    func flag(_ attribute: String) -> FieldAnswer<Bool> { read(attribute) { ($0 as? NSNumber)?.boolValue } }

    func element(_ attribute: String) -> FieldAnswer<AXUIElement> { read(attribute) { AXTree.timed(Browser.element($0)) } }

    func has(_ attribute: String) -> Bool { read(attribute) { _ in true } == .value(true) }

    func settable(_ attribute: String) -> Bool {
        var answer = DarwinBoolean(false)
        return AXUIElementIsAttributeSettable(element, attribute as CFString, &answer) == .success && answer.boolValue
    }
}
