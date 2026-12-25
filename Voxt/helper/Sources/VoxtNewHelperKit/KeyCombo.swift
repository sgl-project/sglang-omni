import CoreGraphics
import Foundation

// The keys of screen.target's action "key", as SGLive's gateway names them.
// Ported from its Python driver (examples/sglive/gateway/desktop/macos_input.py).

/// A key or several held together, with modifiers: "Command+l",
/// "ArrowRight+d", "+".
public struct KeyCombo: Equatable, Sendable {
    public var flags: CGEventFlags = []
    /// Key codes in the order they go down, each once.
    public var keys: [CGKeyCode] = []

    /// nil: there is no such key on this layout.
    public init?(_ text: String, layout: KeyLayout?) {
        var names = Self.split(text)[...]
        while let name = names.first, let flag = Self.modifiers[name] {
            flags.insert(flag)
            names.removeFirst()
        }
        for name in names {
            let code: CGKeyCode
            if let fixed = Self.codes[name] {
                code = fixed
            } else {
                guard let found = layout?.key(name, command: flags.contains(.maskCommand)) else { return nil }
                code = found.code
                if found.shift {
                    guard names.count == 1 else { return nil }
                    // Note (Jiaxin Deng): apps take a shortcut's digit from the number row without Shift too, and Command+Shift+3 is a screenshot.
                    if flags.isEmpty || !("0"..."9").contains(name) { flags.insert(.maskShift) }
                }
            }
            if !keys.contains(code) { keys.append(code) }
        }
        if keys.isEmpty { return nil }
    }

    /// Note (Jiaxin Deng): the app judges the control that has the focus now, but in "Tab+Space" the Space presses the next one.
    public static func find(_ text: String, layout: KeyLayout?) -> Result<KeyCombo, ScreenMiss> {
        guard let combo = KeyCombo(text, layout: layout) else { return .failure(.noKey) }
        return combo.presses && !Set(combo.keys).isDisjoint(with: moving) ? .failure(.movesFocus) : .success(combo)
    }

    /// Return and Space press the control with the focus.
    public var presses: Bool { !Set(keys).isDisjoint(with: Self.pressing) }

    /// Command+Backspace deletes a line in a text field.
    var deletesLine: Bool { flags == .maskCommand && keys == [51] }

    /// Return submits a field of one line.
    public var submits: Bool { keys.contains(36) || keys.contains(76) }

    /// How long the screen may take to follow: these keys can open or close something.
    public var settleMs: Double { flags.isEmpty && Set(keys).isDisjoint(with: Self.slow) ? 120 : 400 }

    /// The names in text in lower case; a "+" at the end is a key of its own.
    static func split(_ text: String) -> [String] {
        // Note (Jiaxin Deng): only what Go's TrimSpace trims, or a shortcut that the app judged as unknown gets pressed.
        func clean(_ part: some StringProtocol) -> String {
            let start = part.unicodeScalars.drop(while: \.properties.isWhitespace)
            let end = start.lastIndex { !$0.properties.isWhitespace }
            return end.map { String(String.UnicodeScalarView(start[...$0])).lowercased() } ?? ""
        }
        let combo = clean(text)
        if combo == "+" { return ["+"] }
        if combo.hasSuffix("+") {
            let before = clean(combo.dropLast())
            if before.hasSuffix("+") {
                return before.dropLast().split(separator: "+", omittingEmptySubsequences: false).map(clean) + ["+"]
            }
        }
        var parts = combo.split(separator: "+", omittingEmptySubsequences: false).map(clean)
        if parts.last == "plus" { parts[parts.count - 1] = "+" }
        return parts
    }

    private static let pressing: Set<CGKeyCode> = [36, 49, 76]
    /// Tab goes to another control, and Escape can close a dialog around this one.
    private static let moving: Set<CGKeyCode> = [48, 53]
    private static let slow: Set<CGKeyCode> = [36, 48, 53, 76]

    private static let modifiers: [String: CGEventFlags] = [
        "cmd": .maskCommand, "command": .maskCommand, "meta": .maskCommand,
        "control": .maskControl, "ctrl": .maskControl,
        "option": .maskAlternate, "alt": .maskAlternate, "shift": .maskShift,
    ]

    /// The keys that type no character, at the same place in every layout.
    private static let codes: [String: CGKeyCode] = {
        var codes: [String: CGKeyCode] = [
            "return": 36, "enter": 36, "numpadenter": 76, "tab": 48, "space": 49, "backspace": 51, "delete": 51,
            "escape": 53, "esc": 53, "home": 115, "pageup": 116, "forwarddelete": 117, "end": 119, "pagedown": 121,
        ]
        for (i, name) in ["left", "right", "down", "up"].enumerated() {
            codes[name] = 123 + CGKeyCode(i)
            codes["arrow" + name] = 123 + CGKeyCode(i)
        }
        for (i, code) in [122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111].enumerated() { codes["f\(i + 1)"] = CGKeyCode(code) }
        return codes
    }()
}
