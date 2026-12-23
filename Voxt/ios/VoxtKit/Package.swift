// swift-tools-version: 5.10
// VoxtKit: the iOS app's logic (VoxtKit) and screens (VoxtUI), over the Go
// core shared with the macOS app (CVoxtCore: libvoxtcore.a, built by
// ../scripts/build-core.sh). `swift test` on a Mac links build/macos's
// library; the app's project links the iOS ones (../App/project.yml).
import Foundation
import PackageDescription

let macLibraries = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../build/macos").standardized.path

let package = Package(
    name: "VoxtKit",
    defaultLocalization: "en",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "VoxtDesign", targets: ["VoxtDesign"]),
        .library(name: "VoxtBridge", targets: ["VoxtBridge"]),
        .library(name: "VoxtKit", targets: ["VoxtKit"]),
        .library(name: "VoxtUI", targets: ["VoxtUI"]),
        // The keyboard extension's: no Go core, to stay small.
        .library(name: "VoxtKeyboard", targets: ["VoxtKeyboard"]),
    ],
    dependencies: [
        // Pure-Swift, zero-Go Live Activity contract from public KotoCore (WANG-316 / WANG-321).
        .package(url: "https://github.com/jt-wang/kotocore.git", exact: "0.1.0"),
    ],
    targets: [
        .target(
            name: "CVoxtCore",
            linkerSettings: [
                .linkedLibrary("voxtcore"),
                .linkedLibrary("resolv"),
                .linkedLibrary("sqlite3", .when(platforms: [.iOS])),
                .linkedFramework("CoreFoundation"),
                .linkedFramework("Security"),
                .unsafeFlags(["-L", macLibraries], .when(platforms: [.macOS])),
            ]
        ),
        // Pure SwiftUI design tokens and shared components (no Go core),
        // usable by both the app (VoxtUI) and the keyboard extension (VoxtKeyboard).
        .target(name: "VoxtDesign"),
        .target(
            name: "VoxtBridge",
            linkerSettings: [
                .linkedLibrary("sqlite3"),
            ]
        ),
        .target(
            name: "VoxtKit",
            dependencies: [
                "CVoxtCore",
                "VoxtBridge",
                .product(name: "KotoLiveActivityKit", package: "kotocore"),
                .product(name: "KotoSessionKit", package: "kotocore"),
            ],
            linkerSettings: [
                .linkedLibrary("sqlite3"),
            ]
        ),
        .target(
            name: "VoxtUI",
            dependencies: [
                "VoxtKit",
                "VoxtBridge",
                "VoxtDesign",
                .product(name: "KotoLiveActivityKit", package: "kotocore"),
            ],
            resources: [.process("Resources")]
        ),
        .target(name: "VoxtKeyboard", dependencies: ["VoxtBridge", "VoxtDesign"], resources: [.process("Resources")]),
        .testTarget(
            name: "VoxtKitTests",
            dependencies: [
                "VoxtKit",
                "VoxtUI",
                "VoxtBridge",
                "VoxtKeyboard",
                "VoxtDesign",
                .product(name: "KotoLiveActivityKit", package: "kotocore"),
                .product(name: "KotoSessionKit", package: "kotocore"),
            ]
        ),
    ]
)
