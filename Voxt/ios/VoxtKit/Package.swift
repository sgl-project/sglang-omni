// swift-tools-version: 5.10
// VoxtKit: the iOS app's logic (VoxtKit) and screens (VoxtUI), over the Go
// core shared with the macOS app (CVoxtCore: libvoxtcore.a, built by
// ../scripts/build-core.sh). `swift test` on a Mac links build/macos's
// library; the app's project links the iOS ones (../App/project.yml).
import Foundation
import PackageDescription

let macLibraries = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../build/macos").standardized.path

// Experimental local models, off by default: VOXT_LOCAL=1 builds VoxtLocal
// (on-device ASR and 4B clean-up) against .local/llama.xcframework, which
// the demo script links in. Without it the package is unchanged.
let local = ProcessInfo.processInfo.environment["VOXT_LOCAL"] == "1"
let localTargets: [Target] = local ? [
    .binaryTarget(name: "llama", path: ".local/llama.xcframework"),
    .target(name: "VoxtLocal", dependencies: ["VoxtKit", "VoxtBridge", "llama"]),
] : []

let package = Package(
    name: "VoxtKit",
    defaultLocalization: "en",
    // The local models need Core ML state (iOS 18, macOS 15); the default build keeps iOS 17.
    platforms: local ? [.iOS("18.0"), .macOS("15.0")] : [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "VoxtKit", targets: ["VoxtKit"]),
        .library(name: "VoxtUI", targets: ["VoxtUI"]),
        // The keyboard extension's: no Go core, to stay small.
        .library(name: "VoxtKeyboard", targets: ["VoxtKeyboard"]),
    ] + (local ? [.library(name: "VoxtLocal", targets: ["VoxtLocal"])] : []),
    targets: [
        .target(
            name: "CVoxtCore",
            linkerSettings: [
                .linkedLibrary("voxtcore"),
                .linkedLibrary("resolv"),
                .linkedFramework("CoreFoundation"),
                .linkedFramework("Security"),
                .unsafeFlags(["-L", macLibraries], .when(platforms: [.macOS])),
            ]
        ),
        .target(name: "VoxtBridge"),
        .target(name: "VoxtKit", dependencies: ["CVoxtCore", "VoxtBridge"]),
        .target(name: "VoxtUI", dependencies: ["VoxtKit", "VoxtBridge"], resources: [.process("Resources")]),
        .target(name: "VoxtKeyboard", dependencies: ["VoxtBridge"], resources: [.process("Resources")]),
        .testTarget(name: "VoxtKitTests",
                    dependencies: ["VoxtKit", "VoxtUI", "VoxtBridge", "VoxtKeyboard"] + (local ? ["VoxtLocal"] : [])),
    ] + localTargets
)
