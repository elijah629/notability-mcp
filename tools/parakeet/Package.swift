// swift-tools-version: 6.0
import PackageDescription
let package = Package(
    name: "NotabilityParakeet",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", revision: "b9d43724cbdb5a980e441fd54180964e94d470f7")
    ],
    targets: [
        .executableTarget(name: "notability-parakeet", dependencies: [
            .product(name: "FluidAudio", package: "FluidAudio")
        ])
    ]
)
