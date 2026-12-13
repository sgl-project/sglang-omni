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
                    }
                    .buttonStyle(.plain)
                    .accessibilityHidden(true)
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
                            .frame(width: 28, height: 28)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityHidden(true)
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
