import CoreGraphics
import Foundation

// screen.target's and screen.act's rules, pure so that they are tested:
// whether a press at a control's middle reaches that control, what the app
// must judge first, which events are the user's own, and who wins when a
// stop and a press meet. Ported from SGLive's Python driver
// (examples/sglive/gateway/accessibility.py, macos.py and macos_input.py).

/// What a press reads besides a look: the live tree, or a test's.
public protocol PressTree: ScreenTree {
    func parent(_ element: Element) -> Element?
    func same(_ a: Element, _ b: Element) -> Bool
    func actions(_ element: Element) -> PressActions
    /// The address of a web page.
    func url(_ element: Element) -> String?
}

public enum PressActions: Equatable, Sendable {
    case names([String])
    case notImplemented
    case unreadable
}

/// Why a control cannot be pressed: a result and a sentence without its name.
public struct ScreenMiss: Error, Equatable, Sendable {
    public var result: String
    public var message: String

    public static let anotherView = ScreenMiss(result: ScreenOutcome.viewChanged, message: "Another window is in front, or the window moved")
    public static let systemPrompt = ScreenMiss(result: ScreenOutcome.viewChanged, message: SystemPrompts.message)
    public static let moved = ScreenMiss(result: ScreenOutcome.viewChanged, message: "The control moved away or changed")
    public static let covered = ScreenMiss(result: ScreenOutcome.viewChanged, message: "Something covers the control")
    public static let relabelled = ScreenMiss(result: ScreenOutcome.viewChanged, message: "What is at the control changed since screen.target")
    public static let disabled = ScreenMiss(result: ScreenOutcome.failed, message: "The control is disabled")
    public static let noPress = ScreenMiss(result: ScreenOutcome.failed, message: "The control has no press action that can be used")
    public static let unanswered = ScreenMiss(result: ScreenOutcome.failed, message: "The app did not answer in time")
    public static let notWatching = ScreenMiss(result: ScreenOutcome.failed, message: "The user's input is not watched any more")
    public static let noEvent = ScreenMiss(result: ScreenOutcome.failed, message: "macOS made no mouse event")
}

/// A control that a press at point reaches.
public struct PressFound: Equatable, Sendable {
    /// The control's name first, then what is around it.
    public var labels: [String]
    /// Its middle now, in global points.
    public var point: CGPoint
    /// ScreenVia.
    public var via: String
    /// It is a text field, which must have the keyboard focus after a click.
    public var field = false
    public var presses: [ScreenPressed] = []
}

public enum PressRules {
    /// How the element at a control's middle belongs to the control.
    enum Hit: Equatable { case direct, labelled, around, layer }

    static let maxDepth = 40
    /// What is around every control of a page.
    static let pageRoles: Set<String> = ["AXWebArea", "AXScrollArea", "AXWindow"]
    /// One of these at the point says that the control moved away.
    static let containers: Set<String> = pageRoles.union(["AXApplication", "AXList", "AXTable"])
    /// A press on anything inside one of these presses it.
    static let pressedRoles: Set<String> = ["AXButton", "AXLink", "AXMenuItem", "AXMenuBarItem", "AXMenuButton", "AXPopUpButton"]

    /// Where and how to press a listed control now, or why not. hit answers
    /// what is at a point. chromium: the app draws its pages with Chromium.
    public static func find<T: PressTree>(_ listed: ListedControl<T.Element>, in tree: T, display: CGRect, chromium: Bool = false,
                                          hit: (CGPoint) -> T.Element?) -> Result<PressFound, ScreenMiss> {
        let element = listed.element
        guard let place = tree.rect(element), place.size.width > 0, place.size.height > 0,
              ScreenRules.kind(role: role(element, in: tree), subrole: tree.string(element, "AXSubrole") ?? "") == listed.control.role,
              label(element, in: tree) == listed.control.name else { return .failure(.moved) }
        guard (tree.number(element, "AXEnabled") ?? 1) != 0 else { return .failure(.disabled) }
        let point = CGPoint(x: place.midX, y: place.midY)
        guard display.contains(point) else { return .failure(.moved) }
        guard let found = hit(point), let way = judge(found, listed, in: tree) else { return .failure(.covered) }
        let actions = tree.actions(element)
        let via: String
        if chromium, isPageButton(listed, hit: found, in: tree) {
            via = ScreenVia.mouse
        } else if case .names(let names) = actions, names.contains("AXPress") {
            via = ScreenVia.ax
        } else if actions == .unreadable || way == .labelled {
            // A click would land on the label's element, not on the control.
            return .failure(.noPress)
        } else {
            via = ScreenVia.mouse
        }
        let labels = distinct([fullLabel(element, in: tree)] + pressedLabels(found, in: tree))
        return .success(PressFound(labels: labels, point: point, via: via, field: FieldRules.isText(element, in: tree),
                                   presses: PageRules.pressed([element, found], in: tree)))
    }

    /// Whether hit is a button of a page, or the text or image that it shows.
    ///
    /// Note (Jiaxin Deng): in a fresh Chromium page AXPress can answer success without a click. The mouse is chosen
    /// before the press, because a second try could submit twice.
    private static func isPageButton<T: PressTree>(_ listed: ListedControl<T.Element>, hit: T.Element, in tree: T) -> Bool {
        guard listed.inPage, listed.control.role == "button" else { return false }
        if tree.same(hit, listed.element) { return true }
        guard let around = tree.parent(hit) else { return false }
        let kind = role(hit, in: tree)
        if tree.same(around, listed.element) { return ["AXStaticText", "AXImage"].contains(kind) }
        // The text can have a group of its own; one that takes presses, or may, is another control.
        guard kind == "AXStaticText", role(around, in: tree) == "AXGroup", let button = tree.parent(around), tree.same(button, listed.element),
              case .names(let names) = tree.actions(around) else { return false }
        return !names.contains("AXPress")
    }

    public static func distinct(_ labels: [String]) -> [String] {
        labels.reduce(into: []) { if !$1.isEmpty, !$0.contains($1) { $0.append($1) } }
    }

    /// Whether every label, or press in a page, found now was among those the app judged.
    public static func judged<Found: Hashable>(_ now: [Found], by then: [Found]) -> Bool { Set(now).isSubset(of: then) }

    /// What is at a point of a Chromium window, or nil while the answers
    /// change. wait lets some time pass, and is false when it is over.
    ///
    // Note (Jiaxin Deng): Chromium answers a hit test with the result of an earlier one, and only then asks the page
    // (CachingAsyncHitTest). So the first answer can be a button that a dialog covers by now.
    public static func settled<T: PressTree>(in tree: T, hit: () -> T.Element?, wait: () -> Bool) -> T.Element? {
        _ = hit()
        var last: T.Element?
        while wait() {
            let now = hit()
            if let last, let now, tree.same(last, now), !isPage(now, in: tree) { return now }
            last = now
        }
        return nil
    }

    /// Chromium can answer with the whole page before it knows what is there.
    static func isPage<T: ScreenTree>(_ element: T.Element, in tree: T) -> Bool {
        pageRoles.contains(role(element, in: tree))
    }

    /// nil: hit covers the control.
    static func judge<T: PressTree>(_ hit: T.Element, _ listed: ListedControl<T.Element>, in tree: T) -> Hit? {
        let element = listed.element
        var chain: [T.Element] = []
        var next: T.Element? = hit
        while let e = next, !tree.same(e, element), chain.count < 6 {
            chain.append(e)
            next = tree.parent(e)
        }
        if let e = next, tree.same(e, element) { return .direct }
        // A styled web radio or checkbox hides its input behind the label it draws.
        if ["radio", "checkbox"].contains(listed.control.role), let parent = tree.parent(element),
           let i = chain.firstIndex(where: { tree.same($0, parent) }), !containers.contains(role(parent, in: tree)),
           chain[..<i].contains(where: { label($0, in: tree) == listed.control.name }) { return .labelled }
        // An app can answer with the group or toolbar around the control.
        if !containers.contains(role(hit, in: tree)), contains(hit, element, in: tree) { return .around }
        return isEmptyLayer(hit, over: element, in: tree) ? .layer : nil
    }

    /// Chrome answers a hit on any of its tabs with an empty group that
    /// spans the tab strip. In a page or a sheet the same group can be the
    /// backdrop of a dialog, which does cover.
    static func isEmptyLayer<T: PressTree>(_ element: T.Element, over control: T.Element, in tree: T) -> Bool {
        guard tree.actions(element) == .names([]), role(element, in: tree) == "AXGroup",
              (tree.elements(element, "AXChildren") ?? []).isEmpty, label(element, in: tree).isEmpty else { return false }
        var next = tree.parent(element)
        for _ in 0..<maxDepth {
            guard let e = next else { return false }
            switch role(e, in: tree) {
            case "AXWebArea", "AXSheet": return false
            case "AXWindow": return contains(e, control, in: tree)
            default: next = tree.parent(e)
            }
        }
        return false
    }

    public static func contains<T: PressTree>(_ ancestor: T.Element, _ element: T.Element, in tree: T) -> Bool {
        var next = tree.parent(element)
        for _ in 0..<maxDepth {
            guard let e = next else { return false }
            if tree.same(e, ancestor) { return true }
            next = tree.parent(e)
        }
        return false
    }

    /// The labels of an element and of the pressed control around it: a page
    /// can answer with the text or the icon in a button.
    static func pressedLabels<T: PressTree>(_ element: T.Element, in tree: T) -> [String] {
        var labels = [fullLabel(element, in: tree)]
        var next: T.Element? = element
        for _ in 0..<maxDepth {
            guard let e = next else { break }
            let kind = role(e, in: tree)
            if pressedRoles.contains(kind) {
                labels.append(fullLabel(e, in: tree))
                break
            }
            if pageRoles.contains(kind) { break }
            next = tree.parent(e)
        }
        return labels
    }

    private static func role<T: ScreenTree>(_ element: T.Element, in tree: T) -> String { tree.string(element, "AXRole") ?? "" }

    // Note (Jiaxin Deng): the app judges the risk from these, and a word like
    // "Delete" can stand after what a look shows of a long name.
    static func fullLabel<T: ScreenTree>(_ element: T.Element, in tree: T) -> String {
        ScreenRules.label(element, role: role(element, in: tree), subrole: tree.string(element, "AXSubrole") ?? "", in: tree, limit: .max)
    }

    private static func label<T: ScreenTree>(_ element: T.Element, in tree: T) -> String {
        ScreenRules.label(element, role: role(element, in: tree), subrole: tree.string(element, "AXSubrole") ?? "", in: tree)
    }

    // MARK: The user's own input

    /// The events of screen.watch's tap.
    public static let watched: CGEventMask = [CGEventType.keyDown, .leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]
        .reduce(0) { $0 | (1 << $1.rawValue) }

    /// Whether an event of the tap is the user's input for the app in front.
    /// ignore is Voxt's process, 0 for none; owner answers whose window
    /// takes a click where the event is.
    /// momentum: the scroll phase after the fingers left the trackpad, else 0.
    public static func counts(_ type: CGEventType, userData: Int64, keyCode: UInt16, targetPid: Int, momentum: Int64, ignore: Int, owner: () -> Int?) -> Bool {
        // Note (Jiaxin Deng): a flick from before the act scrolls on for a second or two.
        guard !InjectedEvent.isOurs(userData), type != .scrollWheel || momentum == 0 else { return false }
        switch type {
        case .keyDown:
            // Note (Jiaxin Deng): macOS sends the globe key's own key down as fn is released, and fn is how the user speaks to Voxt.
            return keyCode != KeyCode.globe && (ignore == 0 || targetPid != ignore)
        case .leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel:
            return ignore == 0 || owner() != ignore
        default:
            return false
        }
    }
}

/// The one place that decides between a press, job.cancel and the user's
/// input, all under one lock: what comes first wins. It holds the one act
/// that runs and answers it once. Thread-safe.
public final class PressGate: @unchecked Sendable {
    private struct Act {
        let job: String
        let watch: Int
        let answer: (ScreenActResult) -> Void
        /// Set once the control may have been pressed.
        var via: String?
        /// Puts back what the press holds: the mouse button.
        var release: (() -> Void)?
        /// Set once it is certain that the press was done.
        var delivered: ScreenActResult?
    }

    private let lock = NSLock()
    private var watches = 0
    private var watching = false
    private var input = false
    private var closed = false
    private var act: Act?
    /// Whether macOS asks the user something (SystemPrompts).
    private let prompt: () -> Bool

    public init(prompt: @escaping () -> Bool = { false }) { self.prompt = prompt }

    /// Whether macOS asks the user something now.
    var prompted: Bool { prompt() }

    /// Starts a new watch, which forgets the input so far, or ends it.
    public func watch(_ on: Bool) {
        lock.withLock {
            watches += 1
            watching = on
            input = false
        }
    }

    /// Whether the watch still waits for its first input.
    public var waiting: Bool { lock.withLock { watching && !input } }

    /// The user's input came; true for the first of a watch.
    public func userInput() -> Bool {
        lock.withLock {
            guard watching, !input else { return false }
            input = true
            return true
        }
    }

    /// Registers an act; answer is called once, also after a cancel.
    public func begin(_ job: String, answer: @escaping (ScreenActResult) -> Void) throws {
        try lock.withLock {
            guard act == nil else { throw RPCError(Code.busy, "Another screen.act runs already") }
            guard watching else { throw RPCError(Code.badRequest, "screen.act needs screen.watch on") }
            act = Act(job: job, watch: watches, answer: answer)
        }
    }

    /// Why job may do nothing any more, or nil.
    public func stopped(_ job: String) -> ScreenActResult? {
        lock.withLock { stop(job) }
    }

    /// Runs event unless job is stopped or macOS asks the user something, else
    /// says why. With via, event may press the control. release runs exactly
    /// once: at letGo, as the act ends, or as the helper exits.
    ///
    /// Note (Jiaxin Deng): event runs under the lock, so a stop that was handled first always wins; keep it to posting.
    public func post(_ job: String, via: String? = nil, release: (() -> Void)? = nil, event: () -> Void) -> ScreenActResult? {
        // Note (Jiaxin Deng): asked here, so that no act can go out without it, but outside the lock, which the user's input waits for.
        let asks = prompt()
        return lock.withLock {
            if let why = stop(job) { return why }
            if asks { return ScreenActResult(.systemPrompt) }
            act?.via = via
            act?.release = release
            event()
            return nil
        }
    }

    /// Puts back what job's press holds, before the job ends.
    public func letGo(_ job: String) {
        lock.withLock {
            guard let act, act.job == job else { return }
            act.release?()
            self.act?.release = nil
        }
    }

    /// Keeps the result of a press that was done, while job still looks for what it changed.
    public func deliver(_ job: String, _ result: ScreenActResult) {
        lock.withLock {
            if act?.job == job { act?.delivered = result }
        }
    }

    /// Ends job with result; a stop wins as long as nothing was pressed.
    public func finish(_ job: String, _ result: ScreenActResult) {
        end(job) { $0.via == nil ? stop(job) ?? result : result }
    }

    /// Ends job at once, whatever it waits for; false when it does not run.
    public func cancel(_ job: String) -> Bool {
        end(job) { act in
            guard let via = act.via else { return Self.cancelled }
            if let done = act.delivered { return done }
            return ScreenActResult(result: ScreenOutcome.unsure, message: "Stopped in the middle", via: via)
        }
    }

    /// The helper exits: nothing is posted any more but the release.
    public func close() {
        lock.withLock {
            closed = true
            act?.release?()
            act?.release = nil
        }
    }

    private static let cancelled = ScreenActResult(result: ScreenOutcome.refused, reason: ScreenReason.cancelled)

    /// Under the lock.
    private func stop(_ job: String) -> ScreenActResult? {
        guard !closed, let act, act.job == job else { return Self.cancelled }
        guard watching, act.watch == watches else { return ScreenActResult(.notWatching) }
        return input ? ScreenActResult(result: ScreenOutcome.refused, reason: ScreenReason.userInput) : nil
    }

    @discardableResult
    private func end(_ job: String, _ result: (Act) -> ScreenActResult) -> Bool {
        let ended: (Act, ScreenActResult)? = lock.withLock {
            guard let act, act.job == job else { return nil }
            act.release?()
            let r = result(act)
            self.act = nil
            return (act, r)
        }
        guard let (act, r) = ended else { return false }
        act.answer(r)
        return true
    }
}
