import Foundation

// screen.look, screen.watch, screen.target and screen.act on the wire: internal/helper/proto/screen_act.go field for field.

public struct ScreenLookParams: Codable, Sendable {
    /// Voxt's process: the picture leaves its windows out.
    public var hide: Int
    /// The process that must be in front, or nothing is looked at.
    public var front: Int?

    /// Why the app in front must not be looked at. The list would offer
    /// Voxt's own buttons, which the picture leaves out.
    public func refuses(_ pid: Int) -> RPCError? {
        if pid <= 0 { return RPCError(Code.internal, "No app is in front") }
        if pid == hide { return RPCError(Code.internal, "Voxt itself is in front") }
        guard let front, front != 0, front != pid else { return nil }
        return RPCError(Code.internal, "Another app is in front than the one the user spoke in", data: .object(["reason": .string(ScreenReason.anotherApp)]))
    }
}

/// A control as the model sees it: entry N-1 of the list is number N.
public struct ScreenControl: Codable, Sendable, Hashable {
    public var role: String
    public var name: String
    /// "checked" or "unchecked" for a checkbox or a radio button, else empty.
    public var state: String
    /// Left, top, right, bottom: points on the display.
    public var rect: [Double]

    public init(role: String, name: String, state: String = "", rect: [Double]) {
        self.role = role
        self.name = name
        self.state = state
        self.rect = rect
    }
}

public struct ScreenLookResult: Codable, Sendable {
    public var view: String
    public var window: String
    public var app: String
    public var title: String
    /// The display, in points.
    public var size: [Double]
    /// The JPEG, in pixels.
    public var imageSize: [Int]
    public var controls: [ScreenControl]
    public var cut: Bool
    /// base64 on the wire.
    public var jpeg: Data

    enum CodingKeys: String, CodingKey {
        case view, window, app, title, size
        case imageSize = "image_size"
        case controls, cut, jpeg
    }

    public init(view: String, window: String, app: String, title: String, size: [Double], imageSize: [Int],
                controls: [ScreenControl], cut: Bool, jpeg: Data) {
        self.view = view
        self.window = window
        self.app = app
        self.title = title
        self.size = size
        self.imageSize = imageSize
        self.controls = controls
        self.cut = cut
        self.jpeg = jpeg
    }
}

// screen.watch, screen.target and screen.act.

public struct ScreenWatchParams: Codable, Sendable {
    /// On again starts a new watch, which forgets the input seen before.
    public var on: Bool
    /// Voxt's process: input on its windows does not count.
    public var ignore: Int?
}

public struct ScreenTargetParams: Codable, Sendable {
    /// The newest screen.look's.
    public var view: String
    /// ScreenAction.
    public var action: String
    /// Of click: its number in that look, from 1.
    public var control: Int?
    /// Of type.
    public var text: String?
    /// Of key: KeyCombo.
    public var key: String?
    /// Of key: how long it stays down; nil: a tap.
    public var ms: Int?
    /// Of open_app.
    public var name: String?
    /// Of key without a view: the process that must be in front.
    public var front: Int?
}

public enum ScreenAction {
    public static let click = "click"
    public static let type = "type"
    public static let key = "key"
    public static let openApp = "open_app"
}

/// What a press does in a web page.
public struct ScreenPressed: Codable, Hashable, Sendable {
    public static let button = "button"
    /// A field of one line, which Return submits.
    public static let field = "field"

    /// button or field.
    public var control: String
    /// Its full name, which may be empty.
    public var name: String
    /// The addresses of the page and of those around it, as PageRules.address cuts them.
    public var pages: [String]

    public init(control: String, name: String, pages: [String]) {
        self.control = control
        self.name = name
        self.pages = pages
    }
}

/// Without target, result says why not.
public struct ScreenTargetResult: Codable, Sendable {
    public var target: String?
    public var labels: [String]?
    /// Of key: the focus is in a text field that can be edited.
    public var editable: Bool?
    /// Of click and key.
    public var presses: [ScreenPressed]?
    /// ScreenOutcome.viewChanged or failed.
    public var result: String?
    /// ScreenReason.anotherApp, of a key without a view, or systemPrompt.
    public var reason: String?
    public var message: String?

    /// Of type and open_app.
    public init(target: String) { self.target = target }

    /// Of click.
    public init(target: String, _ found: PressFound) {
        self.init(target: target, labels: found.labels, presses: found.presses)
    }

    /// Of key.
    public init(target: String, _ found: KeyFound) {
        self.init(target: target, labels: found.labels, presses: found.presses)
        editable = found.editable
    }

    private init(target: String, labels: [String], presses: [ScreenPressed]) {
        self.target = target
        self.labels = labels.isEmpty ? nil : labels
        self.presses = presses.isEmpty ? nil : presses
    }

    public init(_ miss: ScreenMiss) {
        result = miss.result
        reason = miss.reason
        message = miss.message
    }
}

public struct ScreenActParams: Codable, Sendable {
    public var target: String
}

/// Only done and unsure can have changed the screen.
public struct ScreenActResult: Codable, Equatable, Sendable {
    /// ScreenOutcome.
    public var result: String
    /// ScreenReason: of refused, or systemPrompt of viewChanged and unsure.
    public var reason: String?
    public var message: String?
    /// Of done and unsure: ScreenVia.
    public var via: String?
    /// Of done: ScreenChanged; nil when nobody checked.
    public var change: String?
    /// Of seen: ScreenChecked.
    public var checked: String?

    public init(result: String, reason: String? = nil, message: String? = nil, via: String? = nil, change: String? = nil, checked: String? = nil) {
        self.result = result
        self.reason = reason
        self.message = message
        self.via = via
        self.change = change
        self.checked = checked
    }

    public init(_ miss: ScreenMiss) { self.init(result: miss.result, reason: miss.actReason, message: miss.message) }

    /// With what look finds after a done act. nil: not known, and the act stays done.
    public func compared(_ look: () -> ScreenChange?) -> ScreenActResult {
        guard result == ScreenOutcome.done, let found = look() else { return self }
        var told = self
        told.change = found.change
        told.checked = found.checked
        return told
    }
}

public enum ScreenOutcome {
    public static let done = "done"
    public static let refused = "refused"
    public static let viewChanged = "view_changed"
    public static let failed = "failed"
    public static let unsure = "unsure"
}

public enum ScreenReason {
    public static let cancelled = "cancelled"
    public static let userInput = "user_input"
    /// The user spoke in another app than the one in front. Of screen.target,
    /// and in the data of screen.look's error.
    public static let anotherApp = "another_app"
    /// macOS asks the user something (SystemPrompts). Of screen.target and
    /// screen.act, and in the data of screen.look's error.
    public static let systemPrompt = "system_prompt"
}

public enum ScreenChanged {
    public static let seen = "seen"
    public static let none = "none"
}

/// What showed the change.
public enum ScreenChecked {
    /// Typed text that reads back the same.
    public static let value = "value"
    /// The control, the focus, the window's title or the window in front.
    public static let control = "control"
    /// Only pictures, within 96 points of the act.
    public static let near = "near"
    /// Only pictures, elsewhere in the window.
    public static let window = "window"
}

public enum ScreenVia {
    /// The control's press action.
    public static let ax = "ax"
    public static let mouse = "mouse"
    /// Posted keys, also those of a paste.
    public static let key = "key"
    /// An app was opened.
    public static let app = "app"
}
