import Foundation

enum LocalHTTPPolicy {
    static func rejection(headers: [String: String], method: String, port: UInt16, apiKey: String?) -> String? {
        let host = headers["host"]?.lowercased()
        let localHosts = ["127.0.0.1", "localhost", "127.0.0.1:\(port)", "localhost:\(port)"]
        guard let host, localHosts.contains(host),
              headers["origin"] == nil, headers["sec-fetch-site"] == nil, method != "OPTIONS" else {
            return "403 Forbidden"
        }
        if let apiKey, !apiKey.isEmpty {
            let expected = Array("Bearer \(apiKey)".utf8)
            let given = Array((headers["authorization"] ?? "").utf8)
            guard expected.count == given.count,
                  zip(expected, given).reduce(UInt8(0), { $0 | ($1.0 ^ $1.1) }) == 0 else {
                return "401 Unauthorized"
            }
        }
        return nil
    }

    // Give each tokenizer the same validated source, regardless of its image aliases.
    static func inlineImageMessages(_ input: Any) -> Any? {
        guard let messages = input as? [Any] else { return input }
        var normalized = [Any]()
        for item in messages {
            guard var message = item as? [String: Any], let parts = message["content"] as? [Any] else {
                normalized.append(item)
                continue
            }
            var content = [Any]()
            for item in parts {
                guard let part = item as? [String: Any], let type = part["type"] as? String,
                      ["image_url", "image", "input_image"].contains(type) else {
                    content.append(item)
                    continue
                }
                let imageURL = part["image_url"]
                let source = (imageURL as? [String: Any])?["url"] as? String
                    ?? imageURL as? String ?? part["url"] as? String ?? part["image"] as? String
                guard let source, let comma = source.firstIndex(of: ","),
                      source[..<comma].hasPrefix("data:image/"),
                      source[..<comma].hasSuffix(";base64"),
                      source.index(after: comma) < source.endIndex else { return nil }
                content.append(["type": "image_url", "image_url": ["url": source]])
            }
            message["content"] = content
            normalized.append(message)
        }
        return normalized
    }
}
