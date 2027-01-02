import SwiftUI

/// Stacked labeled monospaced text field so technical fields (API URL, model ID)
/// stay self-explanatory even after being filled.
public struct VoxtLabeledField: View {
    public let label: String
    public let placeholder: String
    @Binding public var text: String
    public var identifier: String?
    public var monospaced: Bool

    @Environment(\.voxtTheme) private var theme

    public init(
        label: String,
        placeholder: String,
        text: Binding<String>,
        identifier: String? = nil,
        monospaced: Bool = true
    ) {
        self.label = label
        self.placeholder = placeholder
        self._text = text
        self.identifier = identifier
        self.monospaced = monospaced
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .voxtText(.caption)
                .foregroundStyle(theme.colors.textSecondary.color)

            HStack(spacing: VoxtSpacing.sp2) {
                field
                if !text.isEmpty {
                    Button {
                        text = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 14))
                            .foregroundStyle(theme.colors.textMuted.color)
                            .frame(minWidth: 36, minHeight: 36)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear")
                }
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private var field: some View {
        let base = TextField(placeholder, text: $text)
            .voxtText(monospaced ? .mono : .body)
            .foregroundStyle(theme.colors.textPrimary.color)
            .autocorrectionDisabled(monospaced)
        #if os(iOS)
            .textInputAutocapitalization(monospaced ? .never : .sentences)
        #endif
        if let identifier {
            base.accessibilityIdentifier(identifier)
        } else {
            base
        }
    }
}

/// Labeled API key field: defaults to `SecureField` (preserving `secureTextFields` UI test queries),
/// displays a monochrome saved indicator, and provides an optional reveal toggle.
public struct VoxtSecretField: View {
    public let label: String
    public let placeholder: String
    @Binding public var text: String
    public var savedLabel: String?
    public var isSaved: Bool
    public var identifier: String?

    @State private var revealed = false
    @Environment(\.voxtTheme) private var theme

    public init(
        label: String,
        placeholder: String,
        text: Binding<String>,
        savedLabel: String? = nil,
        isSaved: Bool = false,
        identifier: String? = nil
    ) {
        self.label = label
        self.placeholder = placeholder
        self._text = text
        self.savedLabel = savedLabel
        self.isSaved = isSaved
        self.identifier = identifier
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
                Spacer()
                if isSaved, let savedLabel {
                    HStack(spacing: 4) {
                        VoxtStatusDot(active: true, diameter: 6)
                        Text(savedLabel)
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }

            HStack(spacing: VoxtSpacing.sp2) {
                inputField
                if !text.isEmpty {
                    Button {
                        revealed.toggle()
                    } label: {
                        Image(systemName: revealed ? "eye.slash" : "eye")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .frame(minWidth: 36, minHeight: 36)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(revealed ? "Hide" : "Show")
                }
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private var inputField: some View {
        Group {
            if revealed {
                TextField(placeholder, text: $text)
            } else {
                SecureField(placeholder, text: $text)
            }
        }
        .voxtText(.mono)
        .foregroundStyle(theme.colors.textPrimary.color)
        .autocorrectionDisabled()
        #if os(iOS)
        .textInputAutocapitalization(.never)
        #endif
        .modifier(OptionalIdentifierModifier(identifier: identifier))
    }
}

/// Inline monochrome search bar rendered inside list/form content on frame 0,
/// avoiding iOS 26 navigation-bar drawer push border flicker and modal bottom overlap.
public struct VoxtSearchField: View {
    public let prompt: String
    @Binding public var text: String
    public var identifier: String?

    @Environment(\.voxtTheme) private var theme

    public init(
        _ prompt: String,
        text: Binding<String>,
        identifier: String? = nil
    ) {
        self.prompt = prompt
        self._text = text
        self.identifier = identifier
    }

    public var body: some View {
        HStack(spacing: VoxtSpacing.sp2) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(theme.colors.textMuted.color)

            TextField(prompt, text: $text)
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textPrimary.color)
                .autocorrectionDisabled()
                #if os(iOS)
                .textInputAutocapitalization(.never)
                .submitLabel(.search)
                #endif
                .modifier(OptionalIdentifierModifier(identifier: identifier))

            if !text.isEmpty {
                Button {
                    text = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 15))
                        .foregroundStyle(theme.colors.textMuted.color)
                        .frame(minWidth: 36, minHeight: 36)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Clear")
            }
        }
        .padding(.horizontal, VoxtSpacing.sp3)
        .padding(.vertical, 9)
        .background(
            RoundedRectangle(cornerRadius: VoxtRadius.control, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: VoxtRadius.control, style: .continuous)
                .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
        )
    }
}

private struct OptionalIdentifierModifier: ViewModifier {
    let identifier: String?

    func body(content: Content) -> some View {
        if let identifier {
            content.accessibilityIdentifier(identifier)
        } else {
            content
        }
    }
}
