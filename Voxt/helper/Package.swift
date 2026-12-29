// swift-tools-version:6.0
import Foundation
import PackageDescription

// voxtnew-helper: the small Swift process VoxtNew.app runs beside its Go
// UI, for what Go (MyGo, purego, no cgo) cannot do well: microphone capture
// (AVAudioEngine), the global hotkey event tap (CGEventTap, which must decide
// synchronously whether to swallow a key), text in and out of the app in
// front (Accessibility, the clipboard, posted keys) and browser URLs
// (Accessibility). JSON lines over stdin/stdout: helper
// protocol 1 (docs/helper-protocol.md).
//
// No third-party dependencies; `swift build -c release` takes seconds
// (scripts/build-helper.sh). VoxtNewHelperKit holds the pure logic (the
// wire types, the hotkey recognizer, PCM framing, the app list), so
// `swift test` covers it without permissions, against helper/Fixtures.
//
// voxtnew-ane: a second process for meeting speech on the Neural Engine
// (Core ML): live and offline transcription, Silero VAD on the CPU, and
// Nemotron 3 speaker diarization for merged meetings. VoxtNewANEKit holds
// its pure logic (features, wire, speech gate, live streams, diarization).

/// The helper's own Info.plist, linked into the binary: it names the
/// helper (and its version) when it runs outside VoxtNew.app.
let infoPlist = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Support/Info.plist").path
let aneInfoPlist = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Support/ane-Info.plist").path

let package = Package(
    name: "VoxtNewHelper",
    platforms: [.macOS(.v15)],
    products: [
        .executable(name: "voxtnew-helper", targets: ["VoxtNewHelper"]),
        .executable(name: "voxtnew-ane", targets: ["VoxtNewANE"]),
    ],
    targets: [
        .target(
            name: "VoxtNewHelperKit",
            path: "Sources/VoxtNewHelperKit"
        ),
        .executableTarget(
            name: "VoxtNewHelper",
            dependencies: ["VoxtNewHelperKit"],
            path: "Sources/VoxtNewHelper",
            linkerSettings: [.unsafeFlags(["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist", "-Xlinker", infoPlist])]
        ),
        .target(
            name: "VoxtNewANEKit",
            path: "Sources/VoxtNewANEKit"
        ),
        .executableTarget(
            name: "VoxtNewANE",
            dependencies: ["VoxtNewANEKit"],
            path: "Sources/VoxtNewANE",
            linkerSettings: [.unsafeFlags(["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist", "-Xlinker", aneInfoPlist])]
        ),
        .testTarget(
            name: "VoxtNewANEKitTests",
            dependencies: ["VoxtNewANEKit"],
            path: "Tests/VoxtNewANEKitTests"
        ),
        .testTarget(
            name: "VoxtNewHelperKitTests",
            dependencies: ["VoxtNewHelperKit"],
            path: "Tests/VoxtNewHelperKitTests"
        ),
        .testTarget(
            name: "VoxtNewHelperTests",
            dependencies: ["VoxtNewHelper", "VoxtNewHelperKit"],
            path: "Tests/VoxtNewHelperTests"
        ),
    ]
)
