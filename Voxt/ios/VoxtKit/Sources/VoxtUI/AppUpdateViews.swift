import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// Non-intrusive Home card shown above VoiceInsightsCard when a newer TestFlight or
/// App Store build is available (never shown while recording or transcribing).
struct AppUpdateHomeCard: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    private var localeIdentifier: String {
        model.uiLocale.identifier
    }

    var body: some View {
        if let release = model.availableAppUpdate {
            let channel = model.availableAppUpdateChannel ?? .testFlight
            let summary = release.localizedSummary(for: localeIdentifier)
            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                    HStack(alignment: .center, spacing: VoxtSpacing.sp2) {
                        Text(L("Update · Build %d", release.latestBuild))
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(theme.colors.onInk.color)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3)
                            .background(Capsule().fill(theme.colors.ink.color))

                        Text(channel == .testFlight ? L("TestFlight") : L("App Store"))
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(Capsule().fill(theme.colors.control.color))

                        Spacer(minLength: 0)

                        Button {
                            VoxtHaptics.lightImpact()
                            withAnimation(VoxtMotion.snappy) {
                                model.dismissAppUpdateBanner()
                            }
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .frame(width: 26, height: 26)
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(L("Dismiss"))
                        .accessibilityIdentifier("update.banner.dismiss")
                    }

                    if !summary.isEmpty {
                        Text(summary)
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .lineLimit(2)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    HStack(spacing: VoxtSpacing.sp2) {
                        Button(channel == .testFlight ? L("Update in TestFlight") : L("Update now")) {
                            VoxtHaptics.lightImpact()
                            AppUpdateOpener.open(release: release)
                        }
                        .buttonStyle(.voxt(.primary, size: .compact))
                        .accessibilityIdentifier("update.banner.open")

                        Button(L("What's new")) {
                            VoxtHaptics.lightImpact()
                            model.showAppUpdateSheet = true
                        }
                        .buttonStyle(.voxt(.ghost, size: .compact))
                        .accessibilityIdentifier("update.banner.details")

                        Spacer(minLength: 0)
                    }
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("update.homeCard")
        }
    }
}

/// Bottom sheet showing version diff, bulleted changelog, feedback note, and update CTA.
struct AppUpdateDetailsSheet: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var localeIdentifier: String {
        model.uiLocale.identifier
    }

    var body: some View {
        if let release = model.availableAppUpdate {
            let channel = model.availableAppUpdateChannel ?? .testFlight
            let notes = release.localizedNotes(for: localeIdentifier)
            let summary = release.localizedSummary(for: localeIdentifier)

            VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                HStack(alignment: .top, spacing: VoxtSpacing.sp2) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(L("Update available"))
                            .font(.system(size: 21, weight: .bold))
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(L("%@ · Current %@", release.versionDisplay, AppBuildInfo.currentDisplay))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    Spacer(minLength: 0)
                    Text(channel == .testFlight ? L("TestFlight") : L("App Store"))
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(theme.colors.control.color))
                }

                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    Text(L("What's new in this version"))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)

                    ScrollView {
                        VStack(alignment: .leading, spacing: 10) {
                            let items = notes.isEmpty ? (summary.isEmpty ? [] : [summary]) : notes
                            ForEach(Array(items.enumerated()), id: \.offset) { _, line in
                                HStack(alignment: .top, spacing: 8) {
                                    Circle()
                                        .fill(theme.colors.textPrimary.color)
                                        .frame(width: 4.5, height: 4.5)
                                        .padding(.top, 7)
                                    Text(line)
                                        .voxtText(.callout)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(VoxtSpacing.sp4)
                    }
                    .frame(maxHeight: 240)
                    .background(
                        RoundedRectangle(cornerRadius: VoxtRadius.card, style: .continuous)
                            .fill(theme.colors.control.color)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: VoxtRadius.card, style: .continuous)
                            .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                    )
                }

                Button {
                    VoxtHaptics.lightImpact()
                    AppUpdateOpener.openFeedback()
                } label: {
                    HStack(spacing: 4) {
                        Text(L("Found a bug or have feedback? Tag @thejingtao on X."))
                            .voxtText(.caption)
                            .underline()
                        Image(systemName: "arrow.up.right")
                            .font(.system(size: 10, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 2)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("update.sheet.feedback")

                VStack(spacing: VoxtSpacing.sp2) {
                    Button {
                        VoxtHaptics.lightImpact()
                        AppUpdateOpener.open(release: release)
                    } label: {
                        Text(channel == .testFlight ? L("Open TestFlight to update") : L("Open App Store to update"))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.voxt(.primary, size: .large))
                    .accessibilityIdentifier("update.sheet.open")

                    Button(L("Later")) {
                        VoxtHaptics.lightImpact()
                        model.dismissAppUpdateBanner()
                        dismiss()
                    }
                    .buttonStyle(.voxt(.ghost, size: .regular))
                    .frame(maxWidth: .infinity)
                    .accessibilityIdentifier("update.sheet.later")
                }
            }
            .padding(.horizontal, VoxtSpacing.sp5)
            .padding(.top, VoxtSpacing.sp5)
            .padding(.bottom, VoxtSpacing.sp4)
            .background(theme.colors.canvas.color.ignoresSafeArea())
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)
        }
    }
}

/// Opens `itms-beta://` (or App Store URL) with graceful fallback to the web TestFlight invite link.
public enum AppUpdateOpener {
    public static let feedbackURL = URL(string: "https://x.com/thejingtao")!

    @MainActor
    public static func open(release: AppUpdateChannelRelease) {
        #if os(iOS)
        let primary = URL(string: release.updateURL)
        let fallback = release.fallbackURL.flatMap(URL.init(string:))
        if let primary {
            UIApplication.shared.open(primary, options: [:]) { success in
                if !success, let fallback {
                    UIApplication.shared.open(fallback)
                }
            }
        } else if let fallback {
            UIApplication.shared.open(fallback)
        }
        #endif
    }

    @MainActor
    public static func openFeedback() {
        #if os(iOS)
        UIApplication.shared.open(feedbackURL)
        #endif
    }
}
