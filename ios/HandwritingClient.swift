import Foundation

/// Minimal async client for the TextToHandwriting HTTP API.
/// Coordinates in style examples use the model's canonical millimetre box (x right, y down).
public struct HandwritingClient: Sendable {
    public let baseURL: URL
    private let apiKey: String?
    private let session: URLSession

    public init(baseURL: URL, apiKey: String? = nil, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.apiKey = apiKey
        self.session = session
    }

    public func makeStyle(from samples: [StyleSample]) async throws -> StyleProfile {
        let body = StrokeStyleRequest(samples: samples)
        let request = try jsonRequest(path: "/v1/style/strokes", body: body)
        let (data, response) = try await session.data(for: request)
        try Self.check(response, data: data)
        return try JSONDecoder().decode(StyleProfile.self, from: data)
    }

    public func mergeStyles(_ profiles: [StyleProfile]) async throws -> StyleProfile {
        let request = try jsonRequest(path: "/v1/style/merge", body: StyleMergeRequest(profiles: profiles))
        let (data, response) = try await session.data(for: request)
        try Self.check(response, data: data)
        return try JSONDecoder().decode(StyleProfile.self, from: data)
    }

    /// Extracts a line's labelled glyph strokes from a photo. `transcript` must match
    /// the image left-to-right; use several line crops for a page of handwriting.
    public func makeStyle(from image: Data, filename: String = "writing.png",
                          mimeType: String = "image/png", transcript: String) async throws -> StyleProfile {
        let boundary = "Boundary-\(UUID().uuidString)"
        let safeFilename = filename.replacingOccurrences(of: "\"", with: "_")
            .replacingOccurrences(of: "\r", with: "_").replacingOccurrences(of: "\n", with: "_")
        var request = URLRequest(url: endpoint("/v1/style/image"))
        request.httpMethod = "POST"
        addHeaders(to: &request)
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        var body = Data()
        body.appendUTF8("--\(boundary)\r\nContent-Disposition: form-data; name=\"transcript\"\r\n\r\n\(transcript)\r\n")
        body.appendUTF8("--\(boundary)\r\nContent-Disposition: form-data; name=\"image\"; filename=\"\(safeFilename)\"\r\nContent-Type: \(mimeType)\r\n\r\n")
        body.append(image)
        body.appendUTF8("\r\n--\(boundary)--\r\n")
        request.httpBody = body
        let (data, response) = try await session.data(for: request)
        try Self.check(response, data: data)
        return try JSONDecoder().decode(StyleProfile.self, from: data)
    }

    public func write(_ text: String, style: StyleProfile? = nil,
                      seed: Int = 42, temperature: Double = 0.15,
                      candidates: Int = 8) async throws -> HandwritingResult {
        let body = GenerateRequest(text: text, styleProfile: style, seed: seed,
                                   temperature: temperature, candidates: candidates)
        let request = try jsonRequest(path: "/v1/generate", body: body)
        let (data, response) = try await session.data(for: request)
        try Self.check(response, data: data)
        return try JSONDecoder().decode(HandwritingResult.self, from: data)
    }

    private func endpoint(_ path: String) -> URL {
        URL(string: path, relativeTo: baseURL)!.absoluteURL
    }

    private func addHeaders(to request: inout URLRequest) {
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let apiKey { request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization") }
    }

    private func jsonRequest<T: Encodable>(path: String, body: T) throws -> URLRequest {
        var request = URLRequest(url: endpoint(path))
        request.httpMethod = "POST"
        addHeaders(to: &request)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(body)
        return request
    }

    private static func check(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let message = String(data: data, encoding: .utf8) ?? "Request failed"
            throw HandwritingAPIError.server(message)
        }
    }
}

public struct StylePoint: Codable, Sendable {
    public var x: Double
    public var y: Double
    public init(x: Double, y: Double) { self.x = x; self.y = y }

    public init(from decoder: Decoder) throws {
        var values = try decoder.unkeyedContainer()
        x = try values.decode(Double.self)
        y = try values.decode(Double.self)
    }

    public func encode(to encoder: Encoder) throws {
        var values = encoder.unkeyedContainer()
        try values.encode(x)
        try values.encode(y)
    }
}

public struct StyleSample: Codable, Sendable {
    public var char: String
    public var strokes: [[StylePoint]]
    public init(char: String, strokes: [[StylePoint]]) { self.char = char; self.strokes = strokes }
}

public struct StyleProfile: Codable, Sendable {
    public var format: String
    public var encoderVersion: String
    public var embedding: [Double]
    public var samples: [StyleSample]
    public var referenceChars: [String]

    enum CodingKeys: String, CodingKey {
        case format, embedding, samples
        case encoderVersion = "encoder_version"
        case referenceChars = "reference_chars"
    }
}

private struct StrokeStyleRequest: Encodable {
    var samples: [StyleSample]
}

private struct StyleMergeRequest: Encodable {
    var profiles: [StyleProfile]
}

private struct GenerateRequest: Encodable {
    var text: String
    var styleProfile: StyleProfile?
    var seed: Int
    var temperature: Double
    var candidates: Int
    var lineWidthMM = 185.0
    var previewWidth = 1200

    enum CodingKeys: String, CodingKey {
        case text, seed, temperature, candidates
        case styleProfile = "style_profile"
        case lineWidthMM = "line_width_mm"
        case previewWidth = "preview_width"
    }
}

public struct PenSample: Codable, Sendable {
    public var penDown: Bool
    public var x: Double
    public var y: Double
    public var tMs: Double
    public var pressure: Double

    enum CodingKeys: String, CodingKey {
        case x, y, pressure
        case penDown = "pen_down"
        case tMs = "t_ms"
    }
}

public struct StrokeCanvas: Codable, Sendable {
    public var width: Double
    public var height: Double
}

public struct StrokeDocument: Codable, Sendable {
    public var format: String
    public var text: String
    public var sourceDataset: String
    public var styleReference: String
    public var units: String
    public var canvas: StrokeCanvas
    public var strokes: [PenSample]

    enum CodingKeys: String, CodingKey {
        case format, text, units, canvas, strokes
        case sourceDataset = "source_dataset"
        case styleReference = "style_reference"
    }
}

public struct HandwritingResult: Codable, Sendable {
    public var strokeData: StrokeDocument
    public var previewSVG: String
    public var model: String
    public var styleReferenceCount: Int

    enum CodingKeys: String, CodingKey {
        case model
        case strokeData = "stroke_data"
        case previewSVG = "preview_svg"
        case styleReferenceCount = "style_reference_count"
    }
}

public enum HandwritingAPIError: Error {
    case server(String)
}

private extension Data {
    mutating func appendUTF8(_ string: String) {
        append(contentsOf: string.utf8)
    }
}
