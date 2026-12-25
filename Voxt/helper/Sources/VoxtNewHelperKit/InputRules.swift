import CoreGraphics
import Foundation

// The rules of screen.target's and screen.act's actions "type", "key" and
// "open_app", pure so that they are tested. Ported from SGLive's Python
// driver (examples/sglive/gateway/desktop/accessibility.py and macos.py).

public extension ScreenMiss {
    static let noKey = ScreenMiss(result: ScreenOutcome.failed, message: "There is no such key")
    static let movesFocus = ScreenMiss(result: ScreenOutcome.failed, message: "Tab or Escape can move the focus. Press it first, then Return or Space on its own")
    static let noApp = ScreenMiss(result: ScreenOutcome.failed, message: "There is no app of that name")
    static let anotherApp = ScreenMiss(result: ScreenOutcome.viewChanged, message: "Another app is in front than the one the user spoke in")
    static let focusMoved = ScreenMiss(result: ScreenOutcome.viewChanged, message: "The keyboard focus moved")
    static let voxtFocus = ScreenMiss(result: ScreenOutcome.viewChanged, message: "Voxt itself has the keyboard")
    static let notFocused = ScreenMiss(result: ScreenOutcome.viewChanged, message: "The clicked field did not get the keyboard focus")
    static let clipboardTaken = ScreenMiss(result: ScreenOutcome.failed, message: "Another app changed the clipboard")
    static let noField = ScreenMiss(result: ScreenOutcome.failed, message: "No text field has the keyboard focus. Click the field first, then type")
    static let notOpened = ScreenMiss(result: ScreenOutcome.failed, message: "macOS could not open the app")
    static let secure = ScreenMiss(result: ScreenOutcome.failed, message: "A password field or secure input is active. The user must type there")
    static let unknownField = ScreenMiss(result: ScreenOutcome.failed, message: "The app did not say whether this is a password field")

    /// ScreenReason, for what the user must hear in other words than the gateway's.
    var reason: String? {
        switch self {
        case .anotherApp: ScreenReason.anotherApp
        case .systemPrompt: ScreenReason.systemPrompt
        default: nil
        }
    }

    /// The reason that screen.act gives: only the dialog's.
    var actReason: String? { self == .systemPrompt ? reason : nil }
}

// MARK: Which focus takes text

/// What an app answers about one attribute of the focused element.
public enum FieldAnswer<Value: Equatable>: Equatable {
    case value(Value)
    case missing
    /// It did not answer, also when it was asked again.
    case unanswered

    public var value: Value? {
        if case .value(let found) = self { return found }
        return nil
    }
}

/// Reads the focused element: the live one, or a test's.
public protocol FieldReader {
    func string(_ attribute: String) -> FieldAnswer<String>
    func flag(_ attribute: String) -> FieldAnswer<Bool>
    func has(_ attribute: String) -> Bool
    func settable(_ attribute: String) -> Bool
}

public enum FieldRules {
    static let textRoles: Set<String> = ["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"]

    /// Whether element is a text field by its own role: a look lists AXComboBox with the menus.
    public static func isText<T: ScreenTree>(_ element: T.Element, in tree: T) -> Bool {
        tree.string(element, "AXRole").map(textRoles.contains) ?? false
    }

    /// Why nothing may be typed there, or nil. A flag that the app does not
    /// answer leaves a field writable, an unknown subrole can hide a password field.
    public static func refusal(_ field: some FieldReader, chromium: Bool) -> ScreenMiss? {
        switch field.string("AXSubrole") {
        case .unanswered: return .unknownField
        case .value("AXSecureTextField"): return .secure
        default: return takesText(field, sure: false, chromium: chromium) ? nil : .noField
        }
    }

    /// Whether it certainly is a text field that can be edited.
    public static func isEditable(_ field: some FieldReader) -> Bool {
        let subrole = field.string("AXSubrole")
        return subrole != .unanswered && subrole != .value("AXSecureTextField") && takesText(field, sure: true, chromium: true)
    }

    private static func takesText(_ field: some FieldReader, sure: Bool, chromium: Bool) -> Bool {
        var said = false
        for name in ["AXEnabled", "AXIsEditable", "AXEditable"] {
            switch field.flag(name) {
            case .value(false): return false
            case .value(true): said = said || name != "AXEnabled"
            case .unanswered where sure: return false
            default: break
            }
        }
        // A web page names the root of an editable region.
        if said || field.has("AXEditableAncestor") { return true }
        guard case .value(let role) = field.string("AXRole"), textRoles.contains(role) else { return false }
        // Native editors can take a paste although their value cannot be set.
        return !sure && !chromium || field.settable("AXValue") || field.settable("AXSelectedText")
    }
}

/// Where the keyboard goes.
public enum FocusFound<Element> {
    case element(Element?)
    case voxt
    case elsewhere
    case unanswered

    /// own is what the app in front says, system what macOS says: Voxt's
    /// panel can have the keyboard while another app is in front.
    public init(app: Int, own: FieldAnswer<Element>, system: (element: Element, pid: Int)?, voxt: [Int]) where Element: Equatable {
        if let system, voxt.contains(system.pid) {
            self = .voxt
        } else if case .value(let e) = own {
            // A page's elements can belong to a process of their own.
            self = system.map { $0.pid == app || $0.element == e } ?? true ? .element(e) : .elsewhere
        } else if let system, system.pid == app {
            self = .element(system.element)
        } else if own == .unanswered {
            self = .unanswered
        } else {
            self = system == nil ? .element(nil) : .elsewhere
        }
    }
}

/// Which focus an act may use: the one that the look saw, or, after an act
/// of Voxt's own, the one that this act left.
public struct FocusTrail<Element> {
    public private(set) var focus: Element?
    /// When the screen has followed Voxt's own act; nil: none since focus was read.
    public private(set) var settled: Double?
    private var clicked = false
    /// The text field that Voxt clicked last.
    private var field: Element?

    public init(_ focus: Element?) { self.focus = focus }

    public mutating func acted(settled: Double) { (self.settled, clicked, field) = (settled, false, nil) }

    /// field: the control, if it is a text field.
    public mutating func clicked(settled: Double, field: Element?) { (self.settled, clicked, self.field) = (settled, true, field) }

    /// Why now may not be used, or nil. within: its first element is the second or inside it.
    public func refusal(_ now: Element?, within: (Element, Element) -> Bool, same: (Element, Element) -> Bool) -> ScreenMiss? {
        if let field { return now.map { within($0, field) } == true ? nil : .notFocused }
        if settled != nil { return nil }
        if let focus, let now { return same(focus, now) ? nil : .focusMoved }
        return focus == nil && now == nil ? nil : .focusMoved
    }

    /// Whether a click that opens a field may still take the focus away from now.
    public func mayMove(from now: Element?, same: (Element, Element) -> Bool) -> Bool {
        guard clicked, field == nil, let focus, let now else { return false }
        return same(focus, now)
    }

    /// Whether a miss can pass within a moment: a panel gives the keyboard
    /// back, and a page moves the focus after a click.
    public func mayPass(_ miss: ScreenMiss) -> Bool {
        miss == .voxtFocus || miss == .notFocused || settled != nil && miss == .noField
    }

    /// From now on the focus must be this one. read is the trail that it was
    /// read with: an act that ended since then keeps its effect.
    public mutating func moved(to now: Element?, read: Self) {
        guard settled == read.settled else { return }
        self = Self(now)
    }
}

// MARK: What Return and Space press

/// What the app judges a key by.
public struct KeyFound: Equatable, Sendable {
    public var labels: [String] = []
    public var presses: [ScreenPressed] = []
    /// The focus is in a text field that can be edited. False for Command+Backspace in a dialog.
    public var editable = false

    public init() {}

    /// Whether the app judged all of this, when it judged then.
    public func judged(by then: Self) -> Bool {
        PressRules.judged(labels, by: then.labels) && PressRules.judged(presses, by: then.presses) && (editable || !then.editable)
    }
}

public enum KeyRules {
    static let maxSheets = 60

    /// What combo presses at the focus, for the app to judge.
    public static func find<T: PressTree>(_ combo: KeyCombo, focus: T.Element?, window: T.Element?, editable: Bool, in tree: T) -> KeyFound {
        var found = KeyFound()
        // Note (Jiaxin Deng): in a dialog Command+Backspace presses Delete or Don't Save, also from its text field.
        found.editable = editable && !(combo.deletesLine && inDialog(focus, in: tree))
        guard combo.presses else { return found }
        found.labels = labels(focus: focus, window: window, in: tree)
        found.presses = PageRules.pressed([focus].compactMap { $0 }, submits: combo.submits, in: tree)
        return found
    }

    /// The names of the focused control and of what is around it, then those
    /// of the default buttons of the window and its sheets, for the app to judge.
    static func labels<T: PressTree>(focus: T.Element?, window: T.Element?, in tree: T) -> [String] {
        var found = focus.map { PressRules.pressedLabels($0, in: tree) } ?? []
        var places = window.map { [$0] + (tree.elements($0, "AXChildren") ?? []).prefix(maxSheets).filter { isSheet($0, in: tree) } } ?? []
        var next = focus
        for _ in 0..<PressRules.maxDepth {
            guard let e = next else { break }
            if isSheet(e, in: tree) || tree.string(e, "AXRole") == "AXWindow" { places.append(e) }
            next = tree.parent(e)
        }
        for place in places {
            if let button = tree.element(place, "AXDefaultButton") { found += PressRules.pressedLabels(button, in: tree) }
        }
        return PressRules.distinct(found)
    }

    private static func inDialog<T: PressTree>(_ focus: T.Element?, in tree: T) -> Bool {
        var next = focus
        for _ in 0..<PressRules.maxDepth {
            guard let e = next else { return false }
            if isSheet(e, in: tree) || ["AXDialog", "AXSystemDialog"].contains(tree.string(e, "AXSubrole") ?? "") { return true }
            next = tree.parent(e)
        }
        return false
    }

    private static func isSheet<T: PressTree>(_ element: T.Element, in tree: T) -> Bool { tree.string(element, "AXRole") == "AXSheet" }
}

// MARK: Whether the text went in

public enum TypedText {
    public static let maxValue = 200_000

    /// The result of a paste, from what the field holds at the caret's old
    /// place now and held before. inserted: the field changed too.
    public static func outcome(there: Bool?, wasThere: Bool?, inserted: Bool) -> ScreenActResult {
        switch there {
        // The same text can have stood there before a paste that the app ignored.
        case true? where wasThere != true || inserted:
            return ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.key, change: ScreenChanged.seen, checked: ScreenChecked.value)
        case nil: return InputAct.unsure("The field does not say whether the text went in", via: ScreenVia.key)
        default: return InputAct.unsure("The field does not hold the text as it was sent", via: ScreenVia.key)
        }
    }

    /// Whether the field holds text at location: nil when it cannot be read.
    public static func isAt(_ location: Int?, _ text: String, byRange: (TextRange) -> String?, value: () -> String?) -> Bool? {
        guard let location, location >= 0, location != NSNotFound else { return nil }
        let wanted = plain(text), length = (text as NSString).length
        let ranged = byRange(TextRange(location: location, length: length))
        if let ranged, plain(ranged) == wanted { return true }
        if let all = value() as NSString? {
            return location <= all.length && all.length - location >= length && plain(all.substring(with: NSRange(location: location, length: length))) == wanted
        }
        // An app may answer "" for a range that it cannot read.
        return ranged?.isEmpty == false ? false : nil
    }

    /// Web editors keep some spaces as no-break spaces, and apps differ in their line breaks.
    private static func plain(_ text: String) -> String {
        text.replacingOccurrences(of: "\u{a0}", with: " ").replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
    }
}

public extension PasteParams {
    /// A paste that waits up to verifyMs to see the field change.
    init(typing text: String, verifyMs: Int) {
        self.text = text
        self.verifyMs = verifyMs
        // Note (Jiaxin Deng): a slow app may read the clipboard late, so it has as long as after a dictation: 1000 ms of checks and 500 ms.
        restoreDelayMs = max(0, 1500 - verifyMs)
    }
}

// MARK: Which app is meant

public enum AppName {
    /// Names that people say which are not the app's own.
    static let ids = ["chrome": "com.google.chrome", "textedit": "com.apple.textedit", "finder": "com.apple.finder", "calculator": "com.apple.calculator",
                      "safari": "com.apple.safari", "notes": "com.apple.notes", "preview": "com.apple.preview"]

    /// The app that name means: by its shown name or its file's, with or
    /// without the spaces (SlayTheSpire2.app). A running app comes first.
    public static func find(_ name: String, in apps: [AppInfo]) -> AppInfo? {
        let wanted = plain(name)
        guard !wanted.isEmpty else { return nil }
        func best(_ matches: (AppInfo) -> Bool) -> AppInfo? {
            let found = apps.filter { $0.path != nil && matches($0) }
            return found.first(where: \.running) ?? found.first
        }
        if let id = ids[wanted], let app = best({ $0.bundleId.lowercased() == id }) { return app }
        return best { app in
            plain(app.name) == wanted || app.path.map { plain(($0 as NSString).lastPathComponent) == wanted } ?? false
        }
    }

    /// The names to ask macOS for, which also knows apps outside the
    /// Applications folders: a game's bundle often drops the spaces.
    public static func lookups(_ name: String) -> [String] {
        let shown = name.trimmingCharacters(in: .whitespacesAndNewlines), joined = shown.split(separator: " ").joined()
        if shown.isEmpty || shown.contains("/") { return [] }
        return joined == shown ? [shown] : [shown, joined]
    }

    private static func plain(_ name: String) -> String {
        let joined = name.split(whereSeparator: \.isWhitespace).joined().lowercased()
        return joined.hasSuffix(".app") ? String(joined.dropLast(4)) : joined
    }
}

// MARK: The acts

/// The clock of an act; a test has its own.
public struct ActClock: Sendable {
    public var now: @Sendable () -> Double
    public var sleep: @Sendable (_ ms: Double) async -> Void

    public init(now: @escaping @Sendable () -> Double, sleep: @escaping @Sendable (_ ms: Double) async -> Void) {
        self.now = now
        self.sleep = sleep
    }
}

public enum InputAct {
    /// How often a held key checks that it still has its window.
    static let holdCheckMs = 100.0
    static let openPollMs = 50.0
    public static let openMs = 12_000.0
    /// The panel may still give the keyboard back, and a page move the focus.
    public static let focusMs = 300.0
    public static let focusPollMs = 25.0

    /// What check says is wrong before an act, once Voxt's panel gave the keyboard back.
    public static func ready(_ job: String, _ gate: PressGate, clock: ActClock, check: () async -> ScreenMiss?) async -> ScreenMiss? {
        let end = clock.now() + focusMs
        while true {
            let miss = await check()
            guard miss == .voxtFocus, gate.stopped(job) == nil, clock.now() < end else { return miss }
            await clock.sleep(focusPollMs)
        }
    }

    /// Presses keys once check finds nothing wrong right before them. before sees the screen ahead of that last check.
    public static func press(_ job: String, _ gate: PressGate, ms: Double, clock: ActClock, check: () async -> ScreenMiss?, before: () async -> Void,
                             down: () -> Void, up: @escaping () -> Void, held: () async -> ScreenMiss?) async -> ScreenActResult {
        if let miss = await ready(job, gate, clock: clock, check: check) { return ScreenActResult(miss) }
        await before()
        if let miss = await check() { return ScreenActResult(miss) }
        return await hold(job, gate, ms: ms, clock: clock, down: down, up: up, check: held)
    }

    /// Presses keys and holds them for ms. The gate lets them go before this
    /// returns, or at once when the act ends in any other way. check says what is wrong with the window by now.
    public static func hold(_ job: String, _ gate: PressGate, ms: Double, clock: ActClock, down: () -> Void, up: @escaping () -> Void,
                            check: () async -> ScreenMiss?) async -> ScreenActResult {
        if let why = gate.post(job, via: ScreenVia.key, release: up, event: down) { return why }
        defer { gate.letGo(job) } // before the caller looks at what it did
        let end = clock.now() + ms
        while clock.now() < end {
            await clock.sleep(min(holdCheckMs, end - clock.now()))
            guard clock.now() < end else { break }
            if gate.stopped(job) != nil { return unsure("The key was let go early", via: ScreenVia.key) }
            if let miss = gate.prompted ? .systemPrompt : await check() { return unsure("The key was let go early. " + miss.message, via: ScreenVia.key, for: miss) }
        }
        return ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.key)
    }

    /// Opens an app and waits until it is in front. opened is its process, or
    /// that macOS could not open it; nil: not yet.
    public static func open(_ job: String, _ gate: PressGate, clock: ActClock, start: () -> Void,
                            opened: () -> Result<Int, ScreenMiss>?, front: () -> Int?) async -> ScreenActResult {
        if let why = gate.post(job, via: ScreenVia.app, event: start) { return why }
        let end = clock.now() + openMs
        while true {
            switch opened() {
            case .failure(let miss)?: return ScreenActResult(miss)
            case .success(let pid)? where pid == front(): return ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.app)
            default: break
            }
            // The app cannot come to the front before the user answers.
            if gate.prompted { return unsure(ScreenMiss.systemPrompt.message, via: ScreenVia.app, for: .systemPrompt) }
            guard gate.stopped(job) == nil, clock.now() < end else {
                return unsure("The app did not come to the front in time", via: ScreenVia.app)
            }
            await clock.sleep(openPollMs)
        }
    }

    /// miss: what ended the act early.
    public static func unsure(_ message: String, via: String, for miss: ScreenMiss? = nil) -> ScreenActResult {
        ScreenActResult(result: ScreenOutcome.unsure, reason: miss?.actReason, message: message, via: via)
    }
}
