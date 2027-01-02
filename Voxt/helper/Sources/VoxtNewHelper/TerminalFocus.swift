import ApplicationServices
import Foundation

/// The terminal output may be selected while its input has only a caret.
/// Keep the original AX element across the wait for shortcut keys to lift.
/// AXUIElement may be used on any thread.
struct TerminalFocus: @unchecked Sendable {
    private let element: AXUIElement
    private let owner: pid_t

    init?(_ element: AXUIElement, pid: Int, mode: String, allowCopy: Bool, role: String?, caretOnly: Bool = false) {
        var owner: pid_t = 0
        guard AXUIElementGetPid(element, &owner) == .success, owner > 0, owner == pid,
              Self.recognizes(role: role, mode: mode, allowCopy: allowCopy, caretOnly: caretOnly,
                              attribute: { Browser.attribute(element, $0) }) else { return nil }
        self.element = element
        self.owner = owner
    }

    /// Inspect the focused control, never the window title or the app's name.
    /// Editors can host a terminal and a code view under the same PID.
    static func recognizes(role: String?, mode: String, allowCopy: Bool, caretOnly: Bool,
                           attribute: (String) -> CFTypeRef?) -> Bool {
        guard mode == "xterm" || (mode == "app" && allowCopy) else { return false }
        let text = role == "AXTextArea" || role == "AXTextField"
        guard text || role == "AXGroup" || role == "AXScrollArea" || role == "AXTerminal" else { return false }
        let subrole = attribute(kAXSubroleAttribute) as? String
        guard subrole != "AXSecureTextField", subrole != "AXSearchField" else { return false }
        if role == "AXTerminal" || subrole == "AXTerminal" { return true }
        // Some native terminals expose just an ordinary text area.
        if mode == "app" && role == "AXTextArea" { return true }
        let classes = attribute("AXDOMClassList") as? [String] ?? []
        if text && isTerminalInput(classes: classes, label: attribute(kAXDescriptionAttribute) as? String) { return true }
        guard classes.isEmpty else { return false }
        if let id = attribute(kAXIdentifierAttribute) as? String {
            let key = id.lowercased().filter { $0 != "-" && $0 != "_" }
            if ["terminalview", "terminaltextview", "terminalinput", "terminaloutput", "terminalemulator"].contains(key) { return true }
        }
        if let description = attribute(kAXRoleDescriptionAttribute) as? String,
           ["terminal", "terminal emulator", "terminal view", "终端", "终端模拟器"].contains(description.lowercased()) { return true }
        // A non-empty secondary range is also evidence of a selection behind
        // the input caret. It is not a replacement range for the prompt.
        guard text, allowCopy, caretOnly,
              let ranges = attribute(kAXSelectedTextRangesAttribute) as? [CFTypeRef] else { return false }
        return ranges.contains { value in
            guard CFGetTypeID(value) == AXValueGetTypeID() else { return false }
            var range = CFRange()
            return AXValueGetValue(value as! AXValue, .cfRange, &range) && range.location >= 0 && range.length > 0
        }
    }

    static func isTerminalInput(classes: [String], label: String?) -> Bool {
        if !classes.isEmpty { return classes.contains("xterm-helper-textarea") }
        // Chromium may expose only the accessible label. VS Code adds
        // the terminal number, title and sometimes shortcut instructions.
        guard let first = label?.split(separator: "\n").first else { return false }
        if first == "Terminal input" || first == "终端输入" { return true }
        let name = first.prefix { $0 != "," && $0 != "，" }
        for prefix in ["Terminal ", "终端 "] where name.hasPrefix(prefix) {
            let number = name.dropFirst(prefix.count)
            return !number.isEmpty && number.allSatisfy(\.isNumber)
        }
        return false
    }

    func matches(front: pid_t?, focused: (pid_t) -> AXUIElement?) -> Bool {
        // The system-wide AX focus can be unavailable even when the front
        // app reports its focused element. Use the same fallback as the read.
        guard front == owner, let current = focused(owner) else { return false }
        return CFEqual(element, current)
    }
}
