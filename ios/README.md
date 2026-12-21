# iOS integration

`ios/` is a Swift Package (iOS 15+) containing a small async `URLSession` client; it does not contain a Python runtime or copy model weights into the app. The app can call the API running on a trusted server/local service, then draw the returned `preview_svg` in `WKWebView` (or consume `stroke_data.strokes` in its own SwiftUI `Canvas` / CoreGraphics renderer).

```swift
let client = HandwritingClient(
    baseURL: URL(string: "https://your-api.example")!,
    apiKey: apiKey // optional for local development; enable it on a shared deployment
)
let profile = try await client.makeStyle(from: samples) // captured stylus strokes
let result = try await client.write("A note in my own writing", style: profile)
// result.strokeData.strokes has ordered x/y, penDown, tMs, and pressure values.
```

For direct Pencil input, label every sample with the character the user copied and map canvas points into the model's 13.6 × 20.4 mm writing box (origin top-left, y down). For a canvas box of `widthPx × heightPx`, a simple initial mapping is `xMM = xPx * 13.6 / widthPx`, `yMM = yPx * 20.4 / heightPx`; keep the same box and scale for every sample. About 10–20 different labelled characters is a useful starting profile; more varied examples generally give the style encoder more evidence.

For photos, send a line crop and its exact text transcript. The vectorizer extracts approximate centerline strokes; it cannot reliably OCR an unknown page by itself. Process several line crops, then call `mergeStyles(_:)` to build one profile from up to 40 distinct labelled glyphs. Raw user samples are only held in request memory, are not written to disk, and should be sent only over HTTPS to a server you control. Set `HANDWRITING_API_KEY` on a non-local deployment; the Swift client sends it as a bearer token. Never ship a server API key embedded in a public App Store binary—use an authenticated user/session token or proxy.

Current model profiles contain 64 floating-point style values plus optional reference strokes for geometric calibration. This JSON is versioned (`texttohandwriting-style-v1`) so a future native Core ML/CoreML-compatible inference backend can replace the server without changing the sample-capture concepts. The shipped model currently runs in the Python service; the Swift file is a client, not an offline Swift inference implementation.
