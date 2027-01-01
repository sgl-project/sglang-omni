import SwiftUI

/// Clean monochrome multiline composer input for Translate and Rewrite source text.
///
/// Uses a quiet filled surface (`card`) that reveals a crisp monochrome focus hairline
/// (`borderFocused`) while active, avoiding default system-blue borders.
public struct VoxtTextArea: View {
    @Binding public var text: String
    public let placeholder: String
    public var isFocused: Bool
    public var minHeight: CGFloat
    public var maxHeight: CGFloat

    @Environment(\.voxtTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled

    public init(
        text: Binding<String>,
        placeholder: String,
        isFocused: Bool = false,
        minHeight: CGFloat = 96,
        maxHeight: CGFloat = 168
    ) {
        self._text = text
        self.placeholder = placeholder
        self.isFocused = isFocused
        self.minHeight = minHeight
        self.maxHeight = maxHeight
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: VoxtRadius.card, style: .continuous)
        editor
            .frame(minHeight: minHeight, maxHeight: maxHeight)
            .padding(.horizontal, VoxtSpacing.sp3)
            .padding(.vertical, VoxtSpacing.sp2)
            .background(shape.fill(theme.colors.card.color))
            .overlay(
                shape.strokeBorder(
                    isFocused ? theme.colors.borderFocused.color : theme.colors.border.color,
                    lineWidth: isFocused ? VoxtBorder.focused : VoxtBorder.hairline
                )
            )
            .overlay(alignment: .topLeading) {
                if text.isEmpty {
                    Text(placeholder)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textMuted.color)
                        .padding(.horizontal, VoxtSpacing.sp4)
                        .padding(.vertical, VoxtSpacing.sp4)
                        .allowsHitTesting(false)
                }
            }
            .opacity(isEnabled ? 1.0 : 0.6)
    }

    @ViewBuilder
    private var editor: some View {
        #if os(iOS)
        VoxtTextView(text: $text, color: theme.colors.textPrimary.color)
        #else
        TextEditor(text: $text)
            .voxtText(.body)
            .foregroundStyle(theme.colors.textPrimary.color)
            .scrollContentBackground(.hidden)
        #endif
    }
}
