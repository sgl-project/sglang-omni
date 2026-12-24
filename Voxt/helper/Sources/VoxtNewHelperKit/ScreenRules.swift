import CoreGraphics
import Foundation

// screen.look's rules, pure so that they are tested: which window and
// display a look shows, which controls it lists and in what order, and
// where the list stops. Reading the elements is Accessibility's (the
// helper's ScreenLook). Ported from SGLive's Python driver
// (examples/sglive/gateway/accessibility.py and macos.py).

/// Reads an Accessibility tree: the live one, or a test's.
public protocol ScreenTree {
    associatedtype Element
    func string(_ element: Element, _ attribute: String) -> String?
    func number(_ element: Element, _ attribute: String) -> Int?
    func elements(_ element: Element, _ attribute: String) -> [Element]?
    func element(_ element: Element, _ attribute: String) -> Element?
    /// The element's place in global points.
    func rect(_ element: Element) -> CGRect?
}

/// A listed control and the element that it names.
public struct ListedControl<Element> {
    public var control: ScreenControl
    public var element: Element
}

/// What a look shows: the window in front and the display it is on.
public struct ScreenTarget: Equatable, Sendable {
    public var pid: Int
    /// The window's number; 0 when the app has none.
    public var window: UInt32
    public var bounds: CGRect
    public var displayID: UInt32
    public var display: CGRect

    /// windows are the app's at the normal level, front to back; focused is
    /// the place of its focused window. nil: the window is on no display.
    ///
    /// The focused window wins over the frontmost: Chrome's address
    /// suggestions are a window of their own above the page.
    public init?(pid: Int, windows: [(id: UInt32, bounds: CGRect)], focused: CGRect?, displays: [(id: UInt32, bounds: CGRect)]) {
        let none: (id: UInt32, bounds: CGRect) = (id: 0, bounds: .zero)
        let window = windows.first(where: { $0.bounds == focused }) ?? windows.first ?? none
        func shared(_ display: CGRect) -> CGFloat {
            let part = display.intersection(window.bounds)
            return part.width * part.height
        }
        // A display that was just unplugged has no size.
        let usable = displays.filter { $0.bounds.width > 0 && $0.bounds.height > 0 }
        guard let display = usable.max(by: { shared($0.bounds) < shared($1.bounds) }) else { return nil }
        // A new window slides in for about 400 ms, and a window keeps its
        // place after its display is unplugged.
        guard window.id == 0 || (window.bounds.minX < display.bounds.maxX && display.bounds.minX < window.bounds.maxX
            && window.bounds.minY < display.bounds.maxY && display.bounds.minY < window.bounds.maxY) else { return nil }
        self.pid = pid
        self.window = window.id
        bounds = window.bounds
        displayID = display.id
        self.display = display.bounds
    }

    /// Equal only for the same process, window, position and display.
    public var id: String { "\(pid)/\(window)/\(bounds)/\(displayID)/\(display)" }

    /// The picture's size in pixels.
    public var imageSize: (width: Int, height: Int) {
        let width = ScreenRules.imageWidth
        return (width, max(1, Int((Double(width) * Double(display.height) / Double(display.width)).rounded())))
    }
}

public enum ScreenRules {
    public static let imageWidth = 1280
    /// A larger picture would come near the wire's line limit (maxLine) in base64.
    public static let maxJPEG = 2 << 20
    public static let maxControls = 60
    public static let maxElements = 400
    public static let listMs = 250.0
    public static let maxName = 100
    public static let maxTitle = 200

    static let roles = [
        "AXButton": "button",
        "AXMenuItem": "menu",
        "AXMenuBarItem": "menu",
        "AXTextField": "field",
        "AXTextArea": "text",
        "AXCheckBox": "checkbox",
        "AXComboBox": "dropdown",
        "AXPopUpButton": "dropdown",
        "AXLink": "link",
        "AXRadioButton": "radio",
        "AXTabGroup": "tabs",
        "AXRow": "row",
    ]
    static let subroleNames = [
        "AXCloseButton": "Close window",
        "AXFullScreenButton": "Full screen",
        "AXMinimizeButton": "Minimize window",
    ]
    static let unnamed = [
        "AXTextArea": "Text area",
        "AXTextField": "Text field",
        "AXComboBox": "Dropdown",
        "AXPopUpButton": "Dropdown",
    ]

    /// What a look calls the kind of an element; nil: it is no control.
    static func kind(role: String, subrole: String) -> String? {
        // Note (Jiaxin Deng): macOS 27 calls some switches buttons.
        role == "AXButton" && subrole == "AXSwitch" ? "checkbox" : roles[role]
    }

    /// text on one line, at most limit characters (Unicode scalars, as Python counts).
    public static func oneLine(_ text: String, limit: Int) -> String {
        let line = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return String(line.unicodeScalars.prefix(limit))
    }

    /// The controls of window whose middle is on display, and whether the
    /// list stopped at a limit.
    ///
    /// A web page's controls are visited and listed first, in a list of
    /// their own, so that a browser's toolbar cannot use up their places.
    public static func controls<T: ScreenTree>(of window: T.Element, in tree: T, display: CGRect,
                                               now: () -> Double) -> (listed: [ListedControl<T.Element>], cut: Bool) {
        var page: [T.Element] = []
        var rest = [window]
        var inPage: [ListedControl<T.Element>] = []
        var outside: [ListedControl<T.Element>] = []
        var seen = Set<ScreenControl>()
        var visits = 0
        let deadline = now() + listMs
        while !(page.isEmpty && rest.isEmpty), inPage.count < maxControls, visits < maxElements, now() < deadline {
            visits += 1
            var ofPage = !page.isEmpty
            let element = ofPage ? page.removeFirst() : rest.removeFirst()
            if (tree.number(element, "AXHidden") ?? 0) != 0 { continue }
            let children = tree.elements(element, "AXVisibleChildren") ?? tree.elements(element, "AXChildren") ?? []
            let role = tree.string(element, "AXRole") ?? ""
            ofPage = ofPage || role == "AXWebArea"
            if ofPage {
                page.append(contentsOf: children.prefix(maxElements - page.count))
            } else {
                rest.append(contentsOf: children.prefix(maxElements - rest.count))
            }
            guard var control = read(element, role: role, in: tree, display: display) else { continue }
            // Chromium exposes some controls twice, once in the page and once in its own tree.
            guard seen.insert(ScreenControl(role: control.role, name: control.name, rect: control.rect.map { $0.rounded() })).inserted else { continue }
            if control.role == "checkbox" || control.role == "radio" {
                switch tree.number(element, "AXValue") {
                case 1?: control.state = "checked"
                case 0?: control.state = "unchecked"
                default: break
                }
            }
            let entry = ListedControl(control: control, element: element)
            if ofPage { inPage.append(entry) } else { outside.append(entry) }
        }
        let room = maxControls - inPage.count
        let cut = !(page.isEmpty && rest.isEmpty) || outside.count > room
        return (topToBottom(inPage) + topToBottom(Array(outside.prefix(room))), cut)
    }

    /// element as a control, without its state; nil when it is none, is
    /// disabled, a password field, without a name, or off display.
    private static func read<T: ScreenTree>(_ element: T.Element, role: String, in tree: T, display: CGRect) -> ScreenControl? {
        // Note (Jiaxin Deng): a text area has no AXEnabled, for example the document in TextEdit; only an explicit 0 is disabled.
        guard roles[role] != nil, (tree.number(element, "AXEnabled") ?? 1) != 0 else { return nil }
        let subrole = tree.string(element, "AXSubrole") ?? ""
        guard let kind = kind(role: role, subrole: subrole), subrole != "AXSecureTextField" else { return nil }
        let name = label(element, role: role, subrole: subrole, in: tree)
        // size.width, not width: CGRect hides a negative size.
        guard !name.isEmpty, let place = tree.rect(element), place.size.width > 0, place.size.height > 0 else { return nil }
        let r = place.offsetBy(dx: -display.minX, dy: -display.minY)
        guard r.midX >= 0, r.midX < display.width, r.midY >= 0, r.midY < display.height else { return nil }
        return ScreenControl(role: kind, name: name, rect: [Double(r.minX), Double(r.minY), Double(r.maxX), Double(r.maxY)])
    }

    /// The name an element shows, "" for none.
    static func label<T: ScreenTree>(_ element: T.Element, role: String, subrole: String, in tree: T,
                                     limit: Int = maxName) -> String {
        for attribute in ["AXTitle", "AXDescription", "AXPlaceholderValue"] {
            let name = oneLine(tree.string(element, attribute) ?? "", limit: limit)
            if !name.isEmpty { return name }
        }
        // Note (Jiaxin Deng): the switches of System Settings have their name only in the text beside them. Another role
        // could be a field, whose value is not for the model.
        if let title = tree.element(element, "AXTitleUIElement"), tree.string(title, "AXRole") == "AXStaticText" {
            let name = oneLine(tree.string(title, "AXValue") ?? tree.string(title, "AXTitle") ?? "", limit: limit)
            if !name.isEmpty { return name }
        }
        return subroleNames[subrole] ?? unnamed[role] ?? ""
    }

    /// Controls that share a name trade places so that they read top to
    /// bottom: the model sees only number, role and name.
    private static func topToBottom<Element>(_ group: [ListedControl<Element>]) -> [ListedControl<Element>] {
        var out = group
        for places in Dictionary(grouping: group.indices, by: { group[$0].control.name }).values where places.count > 1 {
            let sorted = places.map { group[$0] }.sorted {
                ($0.control.rect[1], $0.control.rect[0]) < ($1.control.rect[1], $1.control.rect[0])
            }
            for (place, entry) in zip(places, sorted) { out[place] = entry }
        }
        return out
    }

    /// Whether window shows a web page that has content already.
    public static func hasPage<T: ScreenTree>(_ window: T.Element, in tree: T) -> Bool {
        var queue = [window]
        var visits = 0
        while !queue.isEmpty, visits < maxElements {
            visits += 1
            let element = queue.removeFirst()
            guard let children = tree.elements(element, "AXChildren"), !children.isEmpty else { continue }
            if tree.string(element, "AXRole") == "AXWebArea" { return true }
            queue.append(contentsOf: children.prefix(maxElements - queue.count))
        }
        return false
    }
}
