import SwiftUI

/// Selectable surface treatment for `VoxtCard`.
///
/// Cards stay strictly in the content layer unless `.glass` is explicitly selected
/// for a floating overlay control container.
public enum VoxtCardSurface: Equatable, Sendable, CaseIterable {
    /// Quiet filled surface (`card` / `gray1`) with no outer stroke.
    case filled
    /// Transparent/canvas surface framed by a crisp hairline (`border`).
    case outlined
    /// Crisp elevated monochrome card (`elevatedCard`) with subtle hairline for grouped content.
    case elevated
    /// Floating Liquid Glass surface (for overlay chrome only, never stacked over glass).
    case glass
}

/// Quiet monochrome container for results, history cards, summaries, and grouped content.
public struct VoxtCard<Content: View>: View {
    public var surface: VoxtCardSurface
    public var padding: CGFloat
    public var radius: CGFloat
    @ViewBuilder public var content: () -> Content

    @Environment(\.voxtTheme) private var theme

    public init(
        surface: VoxtCardSurface = .filled,
        padding: CGFloat = VoxtSpacing.sp4,
        radius: CGFloat = VoxtRadius.card,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.surface = surface
        self.padding = padding
        self.radius = radius
        self.content = content
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        let inner = content()
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)

        switch surface {
        case .filled:
            inner.background(shape.fill(theme.colors.card.color))
        case .outlined:
            inner.overlay(shape.strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.standard))
        case .elevated:
            inner
                .background(shape.fill(theme.colors.elevatedCard.color))
                .overlay(shape.strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
        case .glass:
            inner.voxtGlass(.regular, in: shape)
        }
    }
}

/// Quiet, sentence-case section header (`sectionHeader` typography, secondary tone)
/// with an optional trailing value or badge.
public struct VoxtSectionHeader: View {
    public let title: String
    public var trailing: String?

    @Environment(\.voxtTheme) private var theme

    public init(_ title: String, trailing: String? = nil) {
        self.title = title
        self.trailing = trailing
    }

    public var body: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title)
                .voxtText(.sectionHeader)
                .foregroundStyle(theme.colors.textSecondary.color)
            Spacer(minLength: VoxtSpacing.sp2)
            if let trailing, !trailing.isEmpty {
                Text(trailing)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textMuted.color)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Compact monochrome SF Symbol badge used at the leading edge of settings and provider rows.
public struct VoxtIconBadge: View {
    public let symbol: String
    public var prominent: Bool
    public var size: CGFloat
    public var cornerRadius: CGFloat
    public var bordered: Bool

    @Environment(\.voxtTheme) private var theme

    public init(
        _ symbol: String,
        prominent: Bool = false,
        size: CGFloat = 28,
        cornerRadius: CGFloat = 7,
        bordered: Bool = false
    ) {
        self.symbol = symbol
        self.prominent = prominent
        self.size = size
        self.cornerRadius = cornerRadius
        self.bordered = bordered
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        Image(systemName: symbol)
            .font(.system(size: size * 0.48, weight: .semibold))
            .foregroundStyle(prominent ? theme.colors.onInk.color : theme.colors.textPrimary.color)
            .frame(width: size, height: size)
            .background(
                shape.fill(prominent ? theme.colors.ink.color : theme.colors.control.color)
            )
            .overlay {
                if bordered {
                    shape.strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                }
            }
            .accessibilityHidden(true)
    }
}

/// Settings navigation or value row: clean typography-first layout with optional
/// leading symbol (off by default to avoid repetitive icon fatigue), live trailing
/// value preview, and optional monochrome status dot.
public struct VoxtSettingRow: View {
    public var symbol: String?
    public let title: String
    public var subtitle: String?
    public var value: String?
    public var statusActive: Bool?
    /// nil lets a value that names more than one thing wrap instead of hiding its end.
    public var valueLineLimit: Int?
    /// nil lets a subtitle that carries scope or trade-off guidance wrap cleanly.
    public var subtitleLineLimit: Int?
    /// Optional override for destructive or emphasized titles (defaults to theme textPrimary).
    public var titleColor: Color?

    @Environment(\.voxtTheme) private var theme

    public init(
        symbol: String? = nil,
        title: String,
        subtitle: String? = nil,
        value: String? = nil,
        statusActive: Bool? = nil,
        valueLineLimit: Int? = 1,
        subtitleLineLimit: Int? = 1,
        titleColor: Color? = nil
    ) {
        self.symbol = symbol
        self.title = title
        self.subtitle = subtitle
        self.value = value
        self.statusActive = statusActive
        self.valueLineLimit = valueLineLimit
        self.subtitleLineLimit = subtitleLineLimit
        self.titleColor = titleColor
    }

    public var body: some View {
        HStack(spacing: VoxtSpacing.sp3) {
            if let symbol {
                if theme.foundationV2 {
                    Image(systemName: symbol)
                        .font(.system(size: 16, weight: .medium))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .frame(width: 24, alignment: .center)
                        .accessibilityHidden(true)
                } else {
                    VoxtIconBadge(symbol)
                }
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(titleColor ?? theme.colors.textPrimary.color)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.system(size: 12, weight: .regular))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(subtitleLineLimit)
                        .fixedSize(horizontal: false, vertical: subtitleLineLimit == nil)
                }
            }

            Spacer(minLength: VoxtSpacing.sp2)

            if let value, !value.isEmpty {
                HStack(spacing: 5) {
                    if let statusActive {
                        VoxtStatusDot(active: statusActive)
                    }
                    Text(value)
                        .font(theme.foundationV2 ? .system(size: 13.5, weight: .regular).monospacedDigit() : .system(size: 13.5, weight: .regular))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(valueLineLimit)
                        .multilineTextAlignment(.trailing)
                        .truncationMode(.tail)
                }
            } else if let statusActive {
                VoxtStatusDot(active: statusActive)
            }
        }
    }
}

/// Compact glanceable tile for the Settings Readiness overview bar.
public struct VoxtSummaryTile: View {
    public let label: String
    public let value: String
    public var active: Bool

    @Environment(\.voxtTheme) private var theme

    public init(label: String, value: String, active: Bool) {
        self.label = label
        self.value = value
        self.active = active
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 5) {
                VoxtStatusDot(active: active)
                Text(label)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            }
            Text(value)
                .voxtText(.callout)
                .fontWeight(.semibold)
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
                .minimumScaleFactor(0.78)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, VoxtSpacing.sp3)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: VoxtRadius.card, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: VoxtRadius.card, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }
}

/// Numbered monochrome step row for scannable setup flows (Keyboard setup, onboarding).
public struct VoxtStepRow: View {
    public let step: Int
    public let text: String

    @Environment(\.voxtTheme) private var theme

    public init(step: Int, text: String) {
        self.step = step
        self.text = text
    }

    public var body: some View {
        HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
            Text("\(step)")
                .font(.system(size: 12, weight: .semibold, design: theme.foundationV2 ? .default : .rounded).monospacedDigit())
                .foregroundStyle(theme.colors.onInk.color)
                .frame(width: 22, height: 22)
                .background(Circle().fill(theme.colors.ink.color))
                .padding(.top, 1)
                .accessibilityHidden(true)

            Text(text)
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textPrimary.color)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, 2)
    }
}

/// Compact monochrome pill badge for feature names, counts, or status labels.
public struct VoxtBadge: View {
    public let text: String
    public var symbol: String?

    @Environment(\.voxtTheme) private var theme

    public init(_ text: String, symbol: String? = nil) {
        self.text = text
        self.symbol = symbol
    }

    public var body: some View {
        HStack(spacing: VoxtSpacing.sp1) {
            if let symbol {
                Image(systemName: symbol)
                    .font(.system(size: 10.5, weight: .semibold))
            }
            Text(text)
                .voxtText(.caption)
        }
        .foregroundStyle(theme.colors.textSecondary.color)
        .padding(.horizontal, VoxtSpacing.sp2)
        .padding(.vertical, 3)
        .background(
            RoundedRectangle(cornerRadius: VoxtRadius.micro, style: .continuous)
                .fill(theme.colors.control.color)
        )
    }
}

/// Restrained empty state: one monochrome glyph, one short line, optional single action.
public struct VoxtEmptyState<Action: View>: View {
    public let symbol: String
    public let title: String
    public let message: String?
    @ViewBuilder public var action: () -> Action

    @Environment(\.voxtTheme) private var theme

    public init(
        symbol: String,
        title: String,
        message: String? = nil,
        @ViewBuilder action: @escaping () -> Action = { EmptyView() }
    ) {
        self.symbol = symbol
        self.title = title
        self.message = message
        self.action = action
    }

    public var body: some View {
        VStack(spacing: VoxtSpacing.sp3) {
            Image(systemName: symbol)
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(theme.colors.textMuted.color)
                .accessibilityHidden(true)
            Text(title)
                .voxtText(theme.foundationV2 ? .cardTitle : .callout)
                .foregroundStyle(theme.foundationV2 ? theme.colors.textPrimary.color : theme.colors.textSecondary.color)
                .multilineTextAlignment(.center)
            if let message, !message.isEmpty {
                Text(message)
                    .voxtText(.callout)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            action()
                .padding(.top, VoxtSpacing.sp1)
        }
        .padding(.horizontal, VoxtSpacing.sp6)
        .padding(.vertical, VoxtSpacing.sp8)
        .frame(maxWidth: .infinity)
    }
}
