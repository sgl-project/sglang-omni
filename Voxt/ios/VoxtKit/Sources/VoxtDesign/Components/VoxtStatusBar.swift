import SwiftUI

/// Minimal monochrome status dot: filled high-contrast ink when active, muted hairline ring when idle.
public struct VoxtStatusDot: View {
    public let active: Bool
    public var diameter: CGFloat

    @Environment(\.voxtTheme) private var theme

    public init(active: Bool, diameter: CGFloat = 7) {
        self.active = active
        self.diameter = diameter
    }

    public var body: some View {
        Group {
            if active {
                Circle()
                    .fill(theme.colors.live.color)
            } else {
                Circle()
                    .strokeBorder(theme.colors.textMuted.color, lineWidth: 1.5)
            }
        }
        .frame(width: diameter, height: diameter)
        .accessibilityHidden(true)
    }
}

/// Floating Liquid Glass status capsule for recording timers, pipeline status, and processing headers.
public struct VoxtStatusPill<Leading: View, Trailing: View>: View {
    public let text: String
    public var textIdentifier: String?
    public var useGlass: Bool
    @ViewBuilder public var leading: () -> Leading
    @ViewBuilder public var trailing: () -> Trailing

    @Environment(\.voxtTheme) private var theme

    public init(
        _ text: String,
        textIdentifier: String? = nil,
        useGlass: Bool = true,
        @ViewBuilder leading: @escaping () -> Leading = { EmptyView() },
        @ViewBuilder trailing: @escaping () -> Trailing = { EmptyView() }
    ) {
        self.text = text
        self.textIdentifier = textIdentifier
        self.useGlass = useGlass
        self.leading = leading
        self.trailing = trailing
    }

    public var body: some View {
        let pill = HStack(spacing: 7) {
            leading()
            statusText
            trailing()
        }
        .padding(.horizontal, 12)
        .frame(minHeight: 30)

        if useGlass {
            pill.voxtGlass(.regular, in: Capsule())
        } else {
            pill
                .background(Capsule().fill(theme.colors.pillTrack.color))
                .overlay(Capsule().strokeBorder(theme.colors.chromeHairline.color, lineWidth: VoxtBorder.hairline))
        }
    }

    @ViewBuilder
    private var statusText: some View {
        let view = Text(text)
            .font(theme.foundationV2 ? .system(size: 12.5, weight: .semibold).monospacedDigit() : .system(size: 12.5, weight: .semibold))
            .foregroundStyle(theme.colors.textPrimary.color)
            .lineLimit(1)
            .minimumScaleFactor(0.85)
        if let textIdentifier {
            view.accessibilityIdentifier(textIdentifier)
        } else {
            view
        }
    }
}

/// Compact single-line status strip used above the tabs while the Voxt keyboard
/// session is active in the background. Strictly pure monochrome.
public struct VoxtLiveStrip: View {
    public let label: String
    public let actionTitle: String
    public let actionIdentifier: String?
    public let onAction: () -> Void

    @Environment(\.voxtTheme) private var theme

    public init(
        label: String,
        actionTitle: String,
        actionIdentifier: String? = nil,
        onAction: @escaping () -> Void
    ) {
        self.label = label
        self.actionTitle = actionTitle
        self.actionIdentifier = actionIdentifier
        self.onAction = onAction
    }

    public var body: some View {
        HStack(spacing: VoxtSpacing.sp2) {
            VoxtStatusDot(active: true)

            Text(label)
                .voxtText(.footnote)
                .foregroundStyle(theme.colors.textSecondary.color)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)

            Spacer(minLength: VoxtSpacing.sp2)

            actionButton
        }
        .padding(.horizontal, VoxtSpacing.gutter)
        .padding(.vertical, VoxtSpacing.sp2)
        .background(theme.colors.card.color)
        .overlay(alignment: .bottom) {
            Rectangle()
                .fill(theme.colors.divider.color)
                .frame(height: VoxtBorder.hairline)
        }
    }

    @ViewBuilder
    private var actionButton: some View {
        let button = Button(actionTitle, action: onAction)
            .buttonStyle(.voxt(.secondary, size: .compact))
        if let actionIdentifier {
            button.accessibilityIdentifier(actionIdentifier)
        } else {
            button
        }
    }
}

/// Semantic tone for inline notices (strictly monochrome contrast hierarchy, matching desktop `ui_tokens.go`).
public enum VoxtNoticeTone: Equatable, Sendable, CaseIterable {
    case neutral
    case success
    case warning
    case error
}

/// Inline status, warning, or error notice.
///
/// Leads with plain user-actionable text on a quiet monochrome surface, and folds raw
/// technical error details behind an expandable `info.circle` disclosure in monospaced text.
public struct VoxtNotice: View {
    public let tone: VoxtNoticeTone
    public let message: String
    public let detail: String?
    public let detailsAccessibilityLabel: String
    public let messageIdentifier: String?

    @State private var showDetail = false
    @Environment(\.voxtTheme) private var theme

    public init(
        tone: VoxtNoticeTone = .neutral,
        message: String,
        detail: String? = nil,
        detailsAccessibilityLabel: String = "Details",
        messageIdentifier: String? = nil
    ) {
        self.tone = tone
        self.message = message
        self.detail = detail
        self.detailsAccessibilityLabel = detailsAccessibilityLabel
        self.messageIdentifier = messageIdentifier
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: VoxtRadius.card, style: .continuous)
        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
            HStack(alignment: .top, spacing: VoxtSpacing.sp2) {
                Image(systemName: symbol)
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(iconColor)
                    .padding(.top, 2)
                    .accessibilityHidden(true)

                messageText

                Spacer(minLength: 0)

                if let detail, !detail.isEmpty {
                    Button {
                        showDetail.toggle()
                    } label: {
                        Image(systemName: showDetail ? "info.circle.fill" : "info.circle")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .frame(width: 28, height: 28)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(detailsAccessibilityLabel)
                }
            }

            if showDetail, let detail, !detail.isEmpty {
                Text(detail)
                    .voxtText(.mono)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, VoxtSpacing.sp1)
            }
        }
        .padding(VoxtSpacing.sp3)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(shape.fill(backgroundFill))
        .overlay {
            shape.strokeBorder(theme.colors.border.color.opacity(0.6), lineWidth: VoxtBorder.hairline)
        }
    }

    @ViewBuilder
    private var messageText: some View {
        let view = Text(message)
            .voxtText(.footnote)
            .foregroundStyle(theme.colors.textPrimary.color)
            .multilineTextAlignment(.leading)
            .lineLimit(nil)
            .fixedSize(horizontal: false, vertical: true)
            .textSelection(.enabled)
        if let messageIdentifier {
            view.accessibilityIdentifier(messageIdentifier)
        } else {
            view
        }
    }

    public static func symbolName(for tone: VoxtNoticeTone) -> String {
        switch tone {
        case .neutral: return "info.circle"
        case .success: return "checkmark.circle"
        case .warning: return "exclamationmark.triangle"
        case .error: return "exclamationmark.circle.fill"
        }
    }

    private var symbol: String {
        Self.symbolName(for: tone)
    }

    private var iconColor: Color {
        switch tone {
        case .neutral, .success: return theme.colors.textPrimary.color
        case .warning: return theme.colors.warning.color
        case .error: return theme.foundationV2 ? theme.colors.danger.color : theme.colors.ink.color
        }
    }

    private var backgroundFill: Color {
        switch tone {
        case .neutral, .success: return theme.colors.card.color
        case .warning: return theme.colors.warningSoft.color
        case .error: return theme.foundationV2 ? theme.colors.dangerSoft.color : theme.colors.recordSoft.color
        }
    }
}
