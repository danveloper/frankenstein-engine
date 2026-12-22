import Foundation

@main
struct LocalHTTPPolicyTests {
    static func main() throws {
        func reject(_ headers: [String: String], method: String = "POST", apiKey: String? = nil) -> String? {
            LocalHTTPPolicy.rejection(headers: headers, method: method, port: 8420, apiKey: apiKey)
        }

        precondition(reject(["host": "127.0.0.1:8420"]) == nil)
        precondition(reject(["host": "LOCALHOST:8420"]) == nil)
        precondition(reject(["host": "localhost:9999"]) == "403 Forbidden")
        precondition(reject(["host": "example.invalid"]) == "403 Forbidden")
        precondition(reject(["host": "localhost", "origin": "https://example.invalid"]) == "403 Forbidden")
        precondition(reject(["host": "localhost", "sec-fetch-site": "cross-site"], method: "GET") == "403 Forbidden")
        precondition(reject(["host": "localhost"], method: "OPTIONS") == "403 Forbidden")
        precondition(reject(["host": "localhost"], apiKey: "test") == "401 Unauthorized")
        precondition(reject(["host": "localhost", "authorization": "Bearer best"], apiKey: "test") == "401 Unauthorized")
        precondition(reject(["host": "localhost", "authorization": "Bearer test"], apiKey: "test") == nil)

        func accepts(_ part: [String: Any]) -> Bool {
            LocalHTTPPolicy.inlineImageMessages([["role": "user", "content": [part]]]) != nil
        }
        precondition(accepts(["type": "text", "text": "hello"]))
        precondition(accepts(["type": "image_url", "image_url": ["url": "data:image/png;base64,YQ=="]]))
        precondition(!accepts(["type": "image_url", "image_url": ["url": "file:///fixture.png"]]))
        precondition(!accepts(["type": "input_image", "url": "https://example.invalid/fixture.png"]))
        precondition(!accepts(["type": "image", "image": "fixture.png"]))
        precondition(!accepts(["type": "image", "path": "fixture.png"]))
        let alias = ["type": "image", "image_url": "data:image/png;base64,YQ==", "path": "fixture.png"]
        let normalized = LocalHTTPPolicy.inlineImageMessages([["content": [alias]]]) as? [[String: Any]]
        let image = (normalized?.first?["content"] as? [[String: Any]])?.first
        precondition(image?["type"] as? String == "image_url" && image?["path"] == nil)
        let responses = try ResponsesRequest([
            "input": [["role": "user", "content": [["type": "input_image", "image_url": "file:///fixture.png"]]]]
        ])
        precondition(LocalHTTPPolicy.inlineImageMessages(responses.generationBody["messages"] ?? []) == nil)
    }
}
