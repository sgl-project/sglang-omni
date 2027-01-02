import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// Lightweight one-time prompt (used in Onboarding and on the main Voice screen for
/// existing users) offering optional experimental in-keyboard recording with clear
/// trade-offs so users can decide for themselves.
struct InKeyboardMicPromptCard: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                HStack(alignment: .center, spacing: VoxtSpacing.sp2) {
                    Text(L("Record right in the keyboard"))
                        .font(.system(size: 14.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    VoxtBadge(L("Experimental"))
                    Spacer(minLength: 0)
                }

                VStack(alignment: .leading, spacing: 6) {
                    HStack(alignment: .top, spacing: 7) {
                        Image(systemName: "checkmark.circle")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.top, 1.5)
                        Text(L("No app switching and no persistent background mic indicator."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    HStack(alignment: .top, spacing: 7) {
                        Image(systemName: "exclamationmark.circle")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .padding(.top, 1.5)
                        Text(L("Noise reduction is weaker in loud places, and closing the keyboard or locking the screen ends the current recording. Change anytime in Settings."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                HStack(spacing: VoxtSpacing.sp2) {
                    Button(L("Turn on")) {
                        VoxtHaptics.lightImpact()
                        withAnimation(VoxtMotion.snappy) {
                            model.enableExperimentalInKeyboardMicFromPrompt()
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .compact))
                    .accessibilityIdentifier("keyboard.prompt.enableInKeyboardMic")

                    Button(L("Keep default")) {
                        VoxtHaptics.lightImpact()
                        withAnimation(VoxtMotion.snappy) {
                            model.dismissInKeyboardMicPrompt()
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .accessibilityIdentifier("keyboard.prompt.dismissInKeyboardMic")

                    Spacer(minLength: 0)
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("keyboard.inKeyboardMicPrompt")
    }
}

/// How to turn the Voxt keyboard on, and what it does: live status card,
/// scannable numbered steps, auto-ready switch, and one primary Settings button.
struct KeyboardSettings: View {
    @ObservedObject var model: AppModel
    var focusMicToggle: Bool = false
    @State private var highlightMicToggle = false
    @State private var showingInKeyboardMicUnavailableAlert = false
    @State private var showingSpeechPicker = false
    @Environment(\.voxtTheme) private var theme

    private var inKeyboardMicActive: Bool {
        model.canSupportInKeyboardMic && model.settings.developer.experimentalInKeyboardMic
    }

    var body: some View {
        ScrollViewReader { proxy in
            Form {
                Section {
                    HStack(spacing: VoxtSpacing.sp3) {
                        Image(systemName: model.keyboardActive ? "checkmark.circle.fill" : "circle")
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(model.keyboardActive ? theme.colors.ink.color : theme.colors.textMuted.color)
                        VoxtSettingRow(
                            title: L("Background mic host"),
                            value: model.keyboardActive ? L("Ready") : L("Standby")
                        )
                        if model.keyboardActive {
                            Button(L("Turn off")) {
                                model.turnOffKeyboard()
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .accessibilityIdentifier("keyboard.turnOff")
                        }
                    }
                    HStack(spacing: VoxtSpacing.sp3) {
                        Image(systemName: "checkmark.circle")
                            .font(.system(size: 17, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                        VoxtSettingRow(
                            title: L("Add Voxt keyboard & allow Full Access"),
                            subtitle: L("Required once in iOS Settings so Voxt can type in any app")
                        )
                    }
                } header: {
                    VoxtSectionHeader(L("Readiness"))
                        .textCase(nil)
                }

                Section {
                    Button {
                        VoxtHaptics.selection()
                        model.settings.developer.experimentalInKeyboardMic = false
                    } label: {
                        HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                            Image(systemName: !inKeyboardMicActive ? "checkmark.circle.fill" : "circle")
                                .font(.system(size: 18, weight: .semibold))
                                .foregroundStyle(!inKeyboardMicActive ? theme.colors.ink.color : theme.colors.textMuted.color)
                                .padding(.top, 1)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(L("Host app background mic"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(L("Supports on-device models and noise reduction. Keeps working while the keyboard closes."))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            Spacer(minLength: 0)
                        }
                        .contentShape(Rectangle())
                        .padding(.vertical, 2)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("keyboard.recordingMode.host")

                    Button {
                        VoxtHaptics.selection()
                        if model.canSupportInKeyboardMic {
                            model.settings.developer.experimentalInKeyboardMic = true
                        } else {
                            showingInKeyboardMicUnavailableAlert = true
                        }
                    } label: {
                        HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                            Image(systemName: inKeyboardMicActive ? "checkmark.circle.fill" : "circle")
                                .font(.system(size: 18, weight: .semibold))
                                .foregroundStyle(inKeyboardMicActive ? theme.colors.ink.color : theme.colors.textMuted.color)
                                .padding(.top, 1)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(L("Record right in the keyboard"))
                                    .voxtText(.body)
                                    .foregroundStyle(model.canSupportInKeyboardMic ? theme.colors.textPrimary.color : theme.colors.textSecondary.color)
                                Text(L("No switching back to Voxt and no persistent mic indicator. Limited to 60 MB, remote speech only."))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            Spacer(minLength: 0)
                        }
                        .contentShape(Rectangle())
                        .padding(.vertical, 2)
                        .opacity(model.canSupportInKeyboardMic ? 1.0 : 0.6)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("keyboard.experimentalInKeyboardMic")

                    if !model.canSupportInKeyboardMic {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Text(L("Current speech model (%@) runs on-device and cannot run inside the keyboard extension.", model.speechDisplayName))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .fixedSize(horizontal: false, vertical: true)
                            Button(L("Switch speech model")) {
                                showingSpeechPicker = true
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .accessibilityIdentifier("keyboard.switchSpeechModel")
                        }
                        .padding(.vertical, 4)
                    }
                } header: {
                    VoxtSectionHeader(L("Recording mode"))
                        .textCase(nil)
                }
                .listRowBackground(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(theme.colors.elevatedCard.color)
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(
                                    highlightMicToggle ? theme.colors.ink.color : Color.clear,
                                    lineWidth: highlightMicToggle ? 1.5 : 0
                                )
                        )
                )
                .id("keyboard.micToggle")

                if !inKeyboardMicActive {
                    Section {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Text(L("Auto-close mic when idle"))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Picker(L("Auto-close mic when idle"), selection: $model.settings.keyboard.idleTimeout) {
                                Text(L("After each take")).tag(AppSettings.BackgroundMicIdleTimeout.afterEachUse)
                                Text(L("5 min")).tag(AppSettings.BackgroundMicIdleTimeout.fiveMinutes)
                                Text(L("30 min")).tag(AppSettings.BackgroundMicIdleTimeout.thirtyMinutes)
                            }
                            .pickerStyle(.segmented)
                            .labelsHidden()
                            .accessibilityIdentifier("keyboard.idleTimeout")
                        }
                        .padding(.vertical, 2)
                    } header: {
                        VoxtSectionHeader(L("Background standby"))
                            .textCase(nil)
                    } footer: {
                        Text(L("Standby bypasses noise processing to save battery and never records until you speak. On-device models still unload when idle to prevent crashes."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    Section {
                        Toggle(L("Prepare background mic on launch"), isOn: $model.settings.keyboard.ready)
                            .voxtText(.body)
                            .accessibilityIdentifier("keyboard.ready")
                    } footer: {
                        Text(L("Off: Voxt only starts background mic the first time you tap the keyboard mic."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                Section {
                    VoxtStepRow(
                        step: 1,
                        text: L("In Settings → General → Keyboard → Keyboards, add Voxt and allow Full Access (the keyboard reaches this app through it; it sends nothing elsewhere).")
                    )
                    VoxtStepRow(
                        step: 2,
                        text: L("Open Voxt once to keep background audio ready (the orange mic indicator shows). It shuts off automatically after the standby timeout.")
                    )
                    VoxtStepRow(
                        step: 3,
                        text: L("After standby ends, or if iOS closes Voxt, tap the keyboard once to open Voxt and resume.")
                    )
                }

                Section {
                    Button(L("Set up again")) {
                        model.setUpOnboardingAgain()
                    }
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                }

                #if os(iOS)
                Section {
                    Button {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Text(L("Open Settings"))
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 12, weight: .semibold))
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                    .listRowBackground(Color.clear)
                }
                #endif
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Voxt keyboard"))
            .inlineTitle()
            .hideTabBarOnPush()
            .onAppear {
                if focusMicToggle {
                    triggerMicToggleFocus(proxy: proxy)
                }
            }
            .onChange(of: model.keyboardMicFocusNonce) { _, _ in
                triggerMicToggleFocus(proxy: proxy)
            }
            .alert(L("Cannot record right in the keyboard"), isPresented: $showingInKeyboardMicUnavailableAlert) {
                Button(L("Switch speech model")) {
                    showingSpeechPicker = true
                }
                Button(L("OK"), role: .cancel) {}
            } message: {
                Text(model.inKeyboardMicUnavailableMessage)
            }
            .sheet(isPresented: $showingSpeechPicker) {
                ActiveSpeechPickerSheet(model: model)
                    .voxtThemed()
            }
        }
    }

    private func triggerMicToggleFocus(proxy: ScrollViewProxy) {
        withAnimation(VoxtMotion.snappy) {
            proxy.scrollTo("keyboard.micToggle", anchor: .center)
            highlightMicToggle = true
        }
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(2.2))
            withAnimation(.easeOut(duration: 0.35)) {
                highlightMicToggle = false
            }
        }
    }
}
