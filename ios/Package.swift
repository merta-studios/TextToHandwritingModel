// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "HandwritingClient",
    platforms: [.iOS(.v15)],
    products: [.library(name: "HandwritingClient", targets: ["HandwritingClient"])],
    targets: [
        .target(name: "HandwritingClient", path: ".", sources: ["HandwritingClient.swift"])
    ]
)
