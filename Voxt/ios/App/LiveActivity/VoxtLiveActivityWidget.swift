import ActivityKit
import AppIntents
import KotoLiveActivityKit
import SwiftUI
import VoxtBridge
import VoxtDesign
import WidgetKit

/// Pure-Swift, zero-Go Dynamic Island & Lock Screen Live Activity powered by
/// KotoCore's `KotoLiveActivityKit` and styled strictly with `VoxtDesign` monochrome tokens.
///
/// Supports dual-mode presentation (zero unconstrained `ProgressView()`, zero internal jargon):
/// - Streaming mode (`controlMode == "live"`): latest finalized live caption tail + speaker/mic pill.
/// - Batch-only mode (`controlMode == "ambient"`): calm ambient capture reassurance.
@available(iOS 17.0, *)
struct VoxtLiveActivityWidget: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: KotoSessionAttributes.self) { context in
            VoxtLockScreenBanner(state: context.state)
                .activitySystemActionForegroundColor(.primary)
                .widgetURL(DictationChannel.recordingURL)
        } dynamicIsland: { context in
            let isFinishing = context.state.state == "finishing"
            let isPaused = context.state.state == "paused" || context.state.state == "interrupted"
            let isInterrupted = context.state.state == "interrupted"
            return DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    HStack(spacing: 6) {
                        if isFinishing {
                            Image(systemName: "waveform")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(.white.opacity(0.9))
                        } else if isPaused {
                            Image(systemName: "pause.fill")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundStyle(.white.opacity(0.85))
                        } else {
                            Circle()
                                .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                                .frame(width: 7, height: 7)
                        }
                        Text("Voxt")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(.white)
                        Text(expandedStatusLabel(state: context.state))
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.white.opacity(0.78))
                            .lineLimit(1)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(.white.opacity(0.14)))
                    }
                    .padding(.leading, 4)
                }
                DynamicIslandExpandedRegion(.trailing) {
                    if let startedAt = context.state.startedAt, !isFinishing, !isPaused {
                        Text(startedAt, style: .timer)
                            .font(.system(size: 14, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                            .foregroundStyle(.white)
                            .frame(minWidth: 44, alignment: .trailing)
                            .padding(.trailing, 4)
                    } else if isPaused || isFinishing {
                        Text(formattedElapsed(context.state.elapsedSeconds))
                            .font(.system(size: 14, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                            .foregroundStyle(.white.opacity(0.82))
                            .frame(minWidth: 44, alignment: .trailing)
                            .padding(.trailing, 4)
                    }
                }
                DynamicIslandExpandedRegion(.center) {
                    if isFinishing {
                        finishingProgressBar(progress: context.state.progress, isDark: true)
                            .padding(.horizontal, 4)
                    } else if isInterrupted {
                        Text(liveActivityLocalized("Paused by interruption, tap Resume"))
                            .font(.system(size: 12.5, weight: .regular))
                            .foregroundStyle(.white.opacity(0.75))
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 4)
                    } else if context.state.controlMode == "live" && !context.state.primaryLine.isEmpty {
                        Text(context.state.primaryLine)
                            .font(.system(size: 13, weight: .regular))
                            .foregroundStyle(.white.opacity(0.90))
                            .lineLimit(2)
                            .truncationMode(.head)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 4)
                    } else {
                        Text(ambientCaption(secondary: context.state.secondaryLine))
                            .font(.system(size: 12.5, weight: .regular))
                            .foregroundStyle(.white.opacity(0.70))
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 4)
                    }
                }
                DynamicIslandExpandedRegion(.bottom) {
                    if !isFinishing {
                        HStack(spacing: 10) {
                            Button(intent: PauseResumeVoxtLiveActivityIntent()) {
                                HStack(spacing: 5) {
                                    Image(systemName: isPaused ? "play.fill" : "pause.fill")
                                        .font(.system(size: 10, weight: .bold))
                                    Text(liveActivityLocalized(isPaused ? "Resume" : "Pause"))
                                        .font(.system(size: 13, weight: .semibold))
                                }
                                .foregroundStyle(isPaused ? .black : .white)
                                .frame(maxWidth: .infinity)
                                .frame(height: 34)
                                .background(Capsule().fill(isPaused ? .white : .white.opacity(0.16)))
                            }
                            .buttonStyle(.plain)

                            Button(intent: StopVoxtLiveActivityIntent()) {
                                HStack(spacing: 5) {
                                    Image(systemName: "stop.fill")
                                        .font(.system(size: 10, weight: .bold))
                                    Text(liveActivityLocalized("Stop"))
                                        .font(.system(size: 13, weight: .semibold))
                                }
                                .foregroundStyle(isPaused ? .white : .black)
                                .frame(maxWidth: .infinity)
                                .frame(height: 34)
                                .background(Capsule().fill(isPaused ? .white.opacity(0.16) : .white))
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(.horizontal, 4)
                        .padding(.top, 2)
                    }
                }
            } compactLeading: {
                HStack(spacing: 5) {
                    if isFinishing {
                        Image(systemName: "waveform")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                    } else if isPaused {
                        Image(systemName: "pause.fill")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(.white.opacity(0.85))
                    } else {
                        Circle()
                            .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                            .frame(width: 6, height: 6)
                        Image(systemName: context.state.controlMode == "live" ? "waveform" : "mic.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                    }
                }
                .padding(.leading, 4)
            } compactTrailing: {
                if let startedAt = context.state.startedAt, !isFinishing, !isPaused {
                    Text(startedAt, style: .timer)
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(.white)
                        .frame(maxWidth: 48, alignment: .trailing)
                        .padding(.trailing, 4)
                } else if isPaused {
                    Text(formattedElapsed(context.state.elapsedSeconds))
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(.white.opacity(0.85))
                        .frame(maxWidth: 48, alignment: .trailing)
                        .padding(.trailing, 4)
                } else {
                    Text("…")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.8))
                        .padding(.trailing, 4)
                }
            } minimal: {
                if isFinishing {
                    Image(systemName: "waveform")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white)
                } else if isPaused {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.white)
                } else {
                    Circle()
                        .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                        .frame(width: 8, height: 8)
                }
            }
            .widgetURL(DictationChannel.recordingURL)
        }
    }
}

@available(iOS 17.0, *)
private struct VoxtLockScreenBanner: View {
    let state: KotoLiveState
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.isLuminanceReduced) private var isLuminanceReduced

    private var isFinishing: Bool { state.state == "finishing" }
    private var isPaused: Bool { state.state == "paused" || state.state == "interrupted" }
    private var isInterrupted: Bool { state.state == "interrupted" }
    private var isStreamingLive: Bool { state.controlMode == "live" && !state.primaryLine.isEmpty }

    var body: some View {
        let isDark = colorScheme == .dark || isLuminanceReduced
        let fgPrimary: Color = isDark ? .white : .black
        let fgSecondary: Color = isDark ? .white.opacity(0.66) : .black.opacity(0.58)
        let chipBG: Color = isDark ? .white.opacity(0.12) : .black.opacity(0.06)

        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                if isFinishing {
                    Image(systemName: "waveform")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(fgPrimary)
                        .frame(width: 14, height: 14)
                } else if isPaused {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(fgSecondary)
                } else {
                    Circle()
                        .fill(isLuminanceReduced ? Color.gray : Color(red: 1.0, green: 0.23, blue: 0.19))
                        .frame(width: 7, height: 7)
                }

                Text(lockTitle(state: state))
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(fgPrimary)

                if !state.secondaryLine.isEmpty {
                    Text(state.secondaryLine)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(fgSecondary)
                        .lineLimit(1)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(chipBG))
                }

                Spacer(minLength: 4)

                if let startedAt = state.startedAt, !isFinishing, !isPaused {
                    Text(startedAt, style: .timer)
                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(fgPrimary)
                        .frame(minWidth: 44, alignment: .trailing)
                } else if isPaused || (isFinishing && state.elapsedSeconds > 0) {
                    Text(formattedElapsed(state.elapsedSeconds))
                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(fgSecondary)
                        .frame(minWidth: 44, alignment: .trailing)
                }
            }

            if isFinishing {
                finishingProgressBar(progress: state.progress, isDark: isDark)
            } else if isInterrupted {
                Text(liveActivityLocalized("Paused by interruption, tap Resume to continue"))
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(fgSecondary)
                    .lineLimit(1)
            } else if isStreamingLive {
                Text(state.primaryLine)
                    .font(.system(size: 13.5, weight: .regular))
                    .foregroundStyle(fgPrimary.opacity(isLuminanceReduced ? 0.72 : 0.90))
                    .lineLimit(2)
                    .truncationMode(.head)
            } else {
                Text(liveActivityLocalized("Audio saved continuously, transcribes on stop"))
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(fgSecondary)
                    .lineLimit(1)
            }

            if !isLuminanceReduced {
                HStack(spacing: 8) {
                    HStack(spacing: 5) {
                        Image(systemName: isStreamingLive ? "waveform" : "mic.fill")
                            .font(.system(size: 11, weight: .medium))
                        Text(footerStatusHint(state: state, isStreamingLive: isStreamingLive))
                            .font(.system(size: 12, weight: .medium))
                    }
                    .foregroundStyle(fgSecondary)

                    Spacer()

                    if !isFinishing {
                        Button(intent: PauseResumeVoxtLiveActivityIntent()) {
                            Text(liveActivityLocalized(isPaused ? "Resume" : "Pause"))
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundStyle(isPaused ? (isDark ? .black : .white) : fgPrimary)
                                .padding(.horizontal, 12)
                                .frame(height: 30)
                                .background(Capsule().fill(isPaused ? (isDark ? .white : .black) : chipBG))
                        }
                        .buttonStyle(.plain)

                        Button(intent: StopVoxtLiveActivityIntent()) {
                            HStack(spacing: 5) {
                                Image(systemName: "stop.fill")
                                    .font(.system(size: 9.5, weight: .bold))
                                Text(liveActivityLocalized("Stop"))
                                    .font(.system(size: 12.5, weight: .semibold))
                            }
                            .foregroundStyle(isPaused ? fgPrimary : (isDark ? .black : .white))
                            .padding(.horizontal, 14)
                            .frame(height: 30)
                            .background(Capsule().fill(isPaused ? chipBG : (isDark ? .white : .black)))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .activityBackgroundTint(
            isLuminanceReduced
                ? Color.black
                : (isDark ? Color(white: 0.11).opacity(0.92) : Color.white.opacity(0.88))
        )
    }
}

@ViewBuilder
private func finishingProgressBar(progress: Double, isDark: Bool) -> some View {
    let clamped = min(1.0, max(0.25, progress))
    GeometryReader { geo in
        ZStack(alignment: .leading) {
            Capsule()
                .fill(isDark ? Color.white.opacity(0.14) : Color.black.opacity(0.08))
            Capsule()
                .fill(isDark ? Color.white.opacity(0.85) : Color.black.opacity(0.82))
                .frame(width: geo.size.width * clamped)
        }
    }
    .frame(height: 3)
}

private func liveActivityLocalized(_ key: String) -> String {
    let languageTag = DictationChannel.shared()?.resolvedLanguage() ?? ""
    return AppLocalization.string(key, in: .main, language: languageTag)
}

private func liveActivityLocalized(_ key: String, _ args: CVarArg...) -> String {
    let languageTag = DictationChannel.shared()?.resolvedLanguage() ?? ""
    let template = AppLocalization.string(key, in: .main, language: languageTag)
    return String(format: template, locale: AppLocalization.locale(for: languageTag), arguments: args)
}

private func ambientCaption(secondary: String) -> String {
    if secondary.isEmpty {
        return liveActivityLocalized("Saving audio, transcribes on stop")
    }
    return liveActivityLocalized("%@ — Transcribes on stop", secondary)
}

private func expandedStatusLabel(state: KotoLiveState) -> String {
    if state.state == "finishing" {
        return transcribingLabel(stage: state.stage, progress: state.progress)
    }
    if state.state == "interrupted" {
        return liveActivityLocalized("Interrupted")
    }
    if state.state == "paused" {
        return liveActivityLocalized("Paused")
    }
    if !state.secondaryLine.isEmpty {
        return state.secondaryLine
    }
    return liveActivityLocalized("Recording")
}

private func lockTitle(state: KotoLiveState) -> String {
    if state.state == "finishing" {
        return "Voxt \(transcribingLabel(stage: state.stage, progress: state.progress))"
    }
    if state.state == "interrupted" {
        return liveActivityLocalized("Voxt Interrupted")
    }
    if state.state == "paused" {
        return liveActivityLocalized("Voxt Paused")
    }
    return "Voxt"
}

private func footerStatusHint(state: KotoLiveState, isStreamingLive: Bool) -> String {
    if state.state == "finishing" {
        return transcribingLabel(stage: state.stage, progress: state.progress)
    }
    if isStreamingLive {
        return liveActivityLocalized("Live captions")
    }
    return liveActivityLocalized("Audio saved on device")
}

private func formattedElapsed(_ seconds: Int) -> String {
    let clamped = max(0, seconds)
    let m = clamped / 60
    let s = clamped % 60
    return String(format: "%d:%02d", m, s)
}

private func transcribingLabel(stage: String, progress: Double) -> String {
    if progress >= 0.70 {
        return liveActivityLocalized("Polishing…")
    }
    if stage == "translate" {
        return liveActivityLocalized("Translating…")
    }
    return liveActivityLocalized("Transcribing…")
}
