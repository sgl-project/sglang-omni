import SwiftUI

/// Decides when the app's value may replace the text on screen.
///
/// A keyboard writes into the view a few milliseconds before the view reports the change.
/// A redraw in between still carries the old value, and SwiftUI's own `TextEditor` puts that
/// old value back, so the sentence is lost.
struct VoxtTextSync {
    private var known: String

    init(_ text: String) { known = text }

    /// The view reported what it now holds.
    mutating func typed(_ text: String) { known = text }

    /// Whether `value` is new from the app, rather than the one the view already had.
    mutating func shouldWrite(_ value: String) -> Bool {
        guard value != known else { return false }
        known = value
        return true
    }
}

#if os(iOS)
/// Multiline text input that keeps typed text when the page redraws in the middle of a key press.
struct VoxtTextView: UIViewRepresentable {
    @Binding var text: String
    let color: Color

    func makeCoordinator() -> Coordinator { Coordinator(text: $text) }

    func makeUIView(context: Context) -> UITextView {
        let view = UITextView()
        view.delegate = context.coordinator
        view.backgroundColor = .clear
        view.font = .preferredFont(forTextStyle: .body)
        view.adjustsFontForContentSizeCategory = true
        view.text = text
        return view
    }

    func updateUIView(_ view: UITextView, context: Context) {
        context.coordinator.text = $text
        view.textColor = UIColor(color)
        view.isEditable = context.environment.isEnabled
        if context.coordinator.sync.shouldWrite(text) { view.text = text }
    }

    func sizeThatFits(_ proposal: ProposedViewSize, uiView: UITextView, context: Context) -> CGSize? {
        guard let width = proposal.width, width.isFinite else { return nil }
        let height = proposal.height ?? uiView.sizeThatFits(CGSize(width: width, height: .infinity)).height
        return CGSize(width: width, height: height)
    }

    final class Coordinator: NSObject, UITextViewDelegate {
        var text: Binding<String>
        var sync: VoxtTextSync

        init(text: Binding<String>) {
            self.text = text
            sync = VoxtTextSync(text.wrappedValue)
        }

        func textViewDidChange(_ view: UITextView) {
            sync.typed(view.text)
            text.wrappedValue = view.text
        }
    }
}
#endif
