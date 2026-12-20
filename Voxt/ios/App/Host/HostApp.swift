import SwiftUI
import UIKit

// D7 test host: a separate app with two text fields ("a" and "b") and no Voxt code. The test driver sets each field's
// starting text at launch (VOXT_HOST_A, VOXT_HOST_B) and names the run (VOXT_TEST_RUN). Documents/host-events.jsonl gets
// one line per event: the time (seconds since 1970), seconds since boot (the clock the app's and keyboard's event
// streams write), the run, the field, the event and the field's length, SHA-256 prefix and selection.
// - "focus" and "select": the field's state a press starts from (its text and selection before the keyboard writes).
// - "change": the text changed. `kept` says the text before and after the last selection survived, and `ins_len` and
//   `ins_sha` describe what replaced the selection (HostDiff). A write into the wrong field, a truncated or doubled
//   answer, or an edit that overwrote neighbouring text all show up here without the text being written.
@main
struct VoxtHostApp: App {
    var body: some Scene { WindowGroup { HostView() } }
}

struct HostView: View {
    var body: some View {
        VStack(spacing: 12) {
            HostField(name: "a", focus: true).accessibilityIdentifier("host.text")
            HostField(name: "b", focus: false).accessibilityIdentifier("host.text.b")
        }
        .padding()
    }
}

struct HostField: UIViewRepresentable {
    let name: String
    let focus: Bool

    func makeCoordinator() -> HostFieldState { HostFieldState(name: name) }

    func makeUIView(context: Context) -> UITextView {
        let view = UITextView()
        view.font = .preferredFont(forTextStyle: .body)
        view.layer.borderWidth = 1
        view.layer.borderColor = UIColor.separator.cgColor
        view.text = ProcessInfo.processInfo.environment["VOXT_HOST_" + name.uppercased()] ?? ""
        view.delegate = context.coordinator
        context.coordinator.base = (view.text, view.selectedRange)
        if focus { DispatchQueue.main.async { view.becomeFirstResponder() } }
        return view
    }

    func updateUIView(_ view: UITextView, context: Context) {}
}

final class HostFieldState: NSObject, UITextViewDelegate {
    let name: String
    /// The text and selection the next edit is measured against.
    var base: (text: String, selection: NSRange) = ("", NSRange(location: 0, length: 0))

    init(name: String) { self.name = name }

    func textViewDidBeginEditing(_ view: UITextView) { mark("focus", view) }

    func textViewDidChangeSelection(_ view: UITextView) {
        // A text change also moves the caret; that one is logged as "change", not as a new starting point.
        if view.text == base.text { mark("select", view) }
    }

    func textViewDidChange(_ view: UITextView) {
        let diff = HostDiff.of(before: base.text, selection: base.selection, after: view.text)
        var extra = ",\"kept\":\(diff.kept)"
        if let n = diff.insLen, let s = diff.insSha { extra += ",\"ins_len\":\(n),\"ins_sha\":\"\(s)\"" }
        HostLog.append(field: name, event: "change", text: view.text, selection: view.selectedRange, extra: extra)
        base = (view.text, view.selectedRange)
    }

    private func mark(_ event: String, _ view: UITextView) {
        base = (view.text, view.selectedRange)
        HostLog.append(field: name, event: event, text: view.text, selection: view.selectedRange)
    }
}

enum HostLog {
    static let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appending(path: "host-events.jsonl")

    static let run = ProcessInfo.processInfo.environment["VOXT_TEST_RUN"] ?? ""

    static func line(field: String, event: String, text: String, selection: NSRange, extra: String = "", at t: Double,
                     m: Double = ProcessInfo.processInfo.systemUptime) -> String {
        "{\"t\":\(t),\"m\":\(m),\"run\":\"\(run)\",\"field\":\"\(field)\",\"event\":\"\(event)\",\"len\":\(text.count),"
            + "\"sha\":\"\(HostDiff.sha(text))\",\"sel\":[\(selection.location),\(selection.length)]\(extra)}\n"
    }

    static func append(field: String, event: String, text: String, selection: NSRange, extra: String = "") {
        let data = Data(line(field: field, event: event, text: text, selection: selection, extra: extra,
                             at: Date().timeIntervalSince1970).utf8)
        if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(data); try? h.close() }
        else { try? data.write(to: url) }
    }
}
