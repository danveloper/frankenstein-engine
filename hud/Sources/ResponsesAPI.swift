import Foundation

struct ResponsesRequest {
    struct Invalid: Error {
        let message: String
    }

    let generationBody: [String: Any]
    let functionNames: Set<String>
    let customNames: Set<String>
    let stream: Bool

    init(_ body: [String: Any]) throws {
        if let previous = body["previous_response_id"], !(previous is NSNull) {
            throw Invalid(message: "Send the full input history. previous_response_id is unsupported.")
        }
        if body["background"] as? Bool == true || body["store"] as? Bool == true {
            throw Invalid(message: "Only foreground, stateless Responses requests are supported.")
        }
        if let format = (body["text"] as? [String: Any])?["format"] as? [String: Any],
           format["type"] as? String != "text" {
            throw Invalid(message: "Only plain text output is supported.")
        }
        if let limit = body["max_output_tokens"], !(limit is NSNull) {
            guard let count = limit as? Int, count > 0, count <= Int(Int32.max) else {
                throw Invalid(message: "max_output_tokens must be a positive integer.")
            }
        }
        let stream = body["stream"] as? Bool ?? false
        self.stream = stream
        let toolChoice = body["tool_choice"] as? String ?? "auto"
        if let choice = body["tool_choice"], !(choice is String) || !["auto", "none"].contains(toolChoice) {
            throw Invalid(message: "Only auto and none are supported for tool_choice.")
        }

        var generationBody = body
        var tools: [[String: Any]] = []
        var functionNames = Set<String>()
        var customNames = Set<String>()
        if toolChoice != "none" {
            for tool in body["tools"] as? [[String: Any]] ?? [] {
                guard let name = tool["name"] as? String else { continue }
                switch tool["type"] as? String {
                case "function":
                    functionNames.insert(name)
                    var definition = tool
                    definition.removeValue(forKey: "type")
                    tools.append(["type": "function", "function": definition])
                case "custom":
                    customNames.insert(name)
                    let description = tool["description"] as? String ?? ""
                    tools.append(["type": "function", "function": [
                        "name": name,
                        "description": description,
                        "parameters": [
                            "type": "object",
                            "properties": ["input": ["type": "string", "description": "The exact raw text for this tool."]],
                            "required": ["input"],
                            "additionalProperties": false
                        ]
                    ]])
                default:
                    // The local engine only advertises tool types it can render.
                    continue
                }
            }
        }
        self.functionNames = functionNames
        self.customNames = customNames
        generationBody["tools"] = tools
        generationBody["messages"] = try Self.messages(input: body["input"], instructions: body["instructions"] as? String)
        generationBody["max_completion_tokens"] = body["max_output_tokens"]
        self.generationBody = generationBody
    }

    private static func messages(input: Any?, instructions: String?) throws -> [[String: Any]] {
        let items: [[String: Any]]
        if let text = input as? String {
            items = [["role": "user", "content": text]]
        } else if let list = input as? [[String: Any]] {
            items = list
        } else {
            throw Invalid(message: "input must be a string or an array of input items.")
        }

        var messages: [[String: Any]] = []
        if let instructions, !instructions.isEmpty {
            messages.append(["role": "system", "content": instructions])
        }
        for item in items {
            switch item["type"] as? String ?? "message" {
            case "message":
                guard let role = item["role"] as? String,
                      ["system", "developer", "user", "assistant"].contains(role) else {
                    throw Invalid(message: "Invalid input message role.")
                }
                messages.append(["role": role, "content": try content(item["content"])])
            case "function_call", "custom_tool_call":
                guard let id = item["call_id"] as? String, let name = item["name"] as? String else {
                    throw Invalid(message: "Tool calls require call_id and name.")
                }
                let arguments: String
                if item["type"] as? String == "custom_tool_call", let input = item["input"] as? String {
                    let data = try JSONSerialization.data(withJSONObject: ["input": input])
                    arguments = String(decoding: data, as: UTF8.self)
                } else if let value = item["arguments"] as? String {
                    arguments = value
                } else {
                    throw Invalid(message: "Tool calls require arguments or custom input.")
                }
                let call: [String: Any] = [
                    "id": id, "type": "function",
                    "function": ["name": name, "arguments": arguments]
                ]
                if let last = messages.indices.last, messages[last]["role"] as? String == "assistant" {
                    var calls = messages[last]["tool_calls"] as? [[String: Any]] ?? []
                    calls.append(call)
                    messages[last]["tool_calls"] = calls
                } else {
                    messages.append(["role": "assistant", "content": NSNull(), "tool_calls": [call]])
                }
            case "function_call_output", "custom_tool_call_output":
                guard let id = item["call_id"] as? String else {
                    throw Invalid(message: "Tool outputs require call_id.")
                }
                messages.append(["role": "tool", "tool_call_id": id, "content": try content(item["output"])])
            case "reasoning":
                // Clients may replay opaque reasoning items. The engines only consume chat messages.
                continue
            default:
                throw Invalid(message: "Unsupported Responses input item: \(item["type"] ?? "unknown").")
            }
        }
        return messages
    }

    private static func content(_ value: Any?) throws -> Any {
        if let text = value as? String { return text }
        guard let parts = value as? [[String: Any]] else {
            throw Invalid(message: "Message content must be a string or an array of content parts.")
        }
        var chatParts: [[String: Any]] = []
        for part in parts {
            switch part["type"] as? String {
            case "input_text", "output_text":
                guard let text = part["text"] as? String else {
                    throw Invalid(message: "Text content requires text.")
                }
                chatParts.append(["type": "text", "text": text])
            case "input_image":
                guard let url = part["image_url"] as? String else {
                    throw Invalid(message: "Images require image_url.")
                }
                chatParts.append(["type": "image_url", "image_url": ["url": url]])
            default:
                throw Invalid(message: "Unsupported Responses content part: \(part["type"] ?? "unknown").")
            }
        }
        if chatParts.allSatisfy({ $0["type"] as? String == "text" }) {
            return chatParts.compactMap { $0["text"] as? String }.joined(separator: "\n")
        }
        return chatParts
    }
}

// Used first by the request thread, then by the bridge's serial token queue, then by
// the request thread again after runGeneration drains that queue.
final class ResponsesOutput {
    private struct Message {
        let index: Int
        let id: String
        var text = ""

        func part(_ text: String) -> [String: Any] {
            ["type": "output_text", "text": text, "annotations": [], "logprobs": []]
        }

        func item(status: String, includeContent: Bool) -> [String: Any] {
            ["type": "message", "id": id, "role": "assistant", "status": status,
             "content": includeContent ? [part(text)] : []]
        }
    }

    private struct Call {
        let index: Int
        let id: String
        let callID: String
        let name: String
        let isCustom: Bool
        var arguments = ""

        func item(status: String, input: String = "") -> [String: Any] {
            var value: [String: Any] = [
                "id": id, "call_id": callID, "name": name, "status": status,
                "type": isCustom ? "custom_tool_call" : "function_call"
            ]
            if isCustom {
                value["input"] = input
            } else {
                value["arguments"] = arguments
            }
            return value
        }
    }

    private let id: String
    private let model: String
    private let created: Int
    private let request: ResponsesRequest
    private let send: ((Data) -> Bool)?
    private var sequence = 0
    private var nextIndex = 0
    private var message: Message?
    private var calls: [Int: Call] = [:]
    private var output: [Int: [String: Any]] = [:]
    private(set) var connected = true

    init(id: String, model: String, created: Int, request: ResponsesRequest, send: ((Data) -> Bool)?) {
        self.id = id
        self.model = model
        self.created = created
        self.request = request
        self.send = send
    }

    private func event(_ type: String, _ fields: [String: Any]) {
        guard let send, connected else { return }
        var payload = fields
        payload["type"] = type
        payload["sequence_number"] = sequence
        sequence += 1
        guard let data = try? JSONSerialization.data(withJSONObject: payload) else {
            connected = false
            return
        }
        var frame = Data("event: \(type)\ndata: ".utf8)
        frame.append(data)
        frame.append(contentsOf: "\n\n".utf8)
        connected = send(frame)
    }

    private func response(status: String) -> [String: Any] {
        ["id": id, "object": "response", "created_at": created, "model": model,
         "status": status, "output": output.keys.sorted().compactMap { output[$0] },
         "store": false, "error": NSNull(), "incomplete_details": NSNull(), "usage": NSNull()]
    }

    func start() {
        event("response.created", ["response": response(status: "in_progress")])
    }

    @discardableResult
    func receive(_ delta: [String: Any]) -> Bool {
        if let text = delta["content"] as? String, !text.isEmpty {
            appendText(text)
        }
        for call in delta["tool_calls"] as? [[String: Any]] ?? [] {
            appendTool(call)
        }
        return connected
    }

    private func appendText(_ text: String) {
        if message == nil {
            let new = Message(index: nextIndex, id: "msg_\(id.dropFirst(5))_\(nextIndex)")
            nextIndex += 1
            message = new
            event("response.output_item.added", ["output_index": new.index, "item": new.item(status: "in_progress", includeContent: false)])
            event("response.content_part.added", ["output_index": new.index, "item_id": new.id,
                                                  "content_index": 0, "part": new.part("")])
        }
        guard let index = message?.index, let itemID = message?.id else { return }
        message?.text += text
        event("response.output_text.delta", ["output_index": index, "item_id": itemID,
                                             "content_index": 0, "delta": text, "logprobs": []])
    }

    private func finishText(status: String) {
        guard let message else { return }
        self.message = nil
        let fields: [String: Any] = ["output_index": message.index, "item_id": message.id, "content_index": 0]
        event("response.output_text.done", fields.merging(["text": message.text, "logprobs": []]) { _, new in new })
        event("response.content_part.done", fields.merging(["part": message.part(message.text)]) { _, new in new })
        let item = message.item(status: status, includeContent: true)
        output[message.index] = item
        event("response.output_item.done", ["output_index": message.index, "item": item])
    }

    private func appendTool(_ delta: [String: Any]) {
        guard let index = delta["index"] as? Int, let function = delta["function"] as? [String: Any] else { return }
        if calls[index] == nil,
           let callID = delta["id"] as? String, let name = function["name"] as? String {
            let custom = request.customNames.contains(name)
            guard custom || request.functionNames.contains(name) else { return }
            finishText(status: "completed")
            let prefix = custom ? "ctc" : "fc"
            let call = Call(index: nextIndex, id: "\(prefix)_\(id.dropFirst(5))_\(nextIndex)",
                            callID: callID, name: name, isCustom: custom)
            nextIndex += 1
            calls[index] = call
            event("response.output_item.added", ["output_index": call.index, "item": call.item(status: "in_progress")])
        }
        if let call = calls[index], let delta = function["arguments"] as? String, !delta.isEmpty {
            calls[index]?.arguments += delta
            if !call.isCustom {
                event("response.function_call_arguments.delta",
                      ["output_index": call.index, "item_id": call.id, "delta": delta])
            }
        }
    }

    func finish(reason: String, inputTokens: Int, outputTokens: Int, cachedTokens: Int,
                completedCalls: [[String: Any]]) -> [String: Any] {
        let status: String
        switch reason {
        case "stop": status = "completed"
        case "length": status = "incomplete"
        default: status = "failed"
        }
        finishText(status: status == "completed" ? "completed" : "incomplete")
        let completedIDs = Set(completedCalls.compactMap { $0["id"] as? String })
        let validated = calls.values.sorted(by: { $0.index < $1.index }).compactMap { call -> (Call, String)? in
            guard completedIDs.contains(call.callID),
                  let value = (try? JSONSerialization.jsonObject(with: Data(call.arguments.utf8))) as? [String: Any] else {
                return nil
            }
            if call.isCustom {
                guard let raw = value["input"] as? String else { return nil }
                return (call, raw)
            }
            return (call, "")
        }
        let invalidTool = validated.count != completedIDs.count || validated.count != calls.count
        // Only expose complete, valid tool calls for execution. In particular the
        // Chat parser can synthesize a closing brace when generation hits its limit.
        if status == "completed" && !invalidTool {
            for (call, input) in validated {
                let fields: [String: Any] = ["output_index": call.index, "item_id": call.id]
                if call.isCustom {
                    event("response.custom_tool_call_input.delta", fields.merging(["delta": input]) { _, new in new })
                    event("response.custom_tool_call_input.done", fields.merging(["input": input]) { _, new in new })
                } else {
                    event("response.function_call_arguments.done",
                          fields.merging(["arguments": call.arguments, "name": call.name]) { _, new in new })
                }
                let item = call.item(status: "completed", input: input)
                output[call.index] = item
                event("response.output_item.done", ["output_index": call.index, "item": item])
            }
        }
        let finalStatus = status == "completed" && invalidTool ? "failed" : status
        var result = response(status: finalStatus)
        result["usage"] = ["input_tokens": inputTokens, "output_tokens": outputTokens,
                           "total_tokens": inputTokens + outputTokens,
                           "input_tokens_details": ["cached_tokens": cachedTokens],
                           "output_tokens_details": ["reasoning_tokens": 0]]
        if finalStatus == "incomplete" {
            result["incomplete_details"] = ["reason": "max_output_tokens"]
        } else if finalStatus == "failed" {
            result["error"] = ["code": "server_error",
                               "message": invalidTool ? "The model produced an invalid or unsupported tool call." : "Generation failed: \(reason)."]
        } else {
            result["completed_at"] = Int(Date().timeIntervalSince1970)
        }
        event("response.\(finalStatus)", ["response": result])
        return result
    }
}
