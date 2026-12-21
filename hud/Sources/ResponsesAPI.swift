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
//
// Stream shape (one output item at a time, in output_index order):
//   response.created, response.in_progress
//   reasoning item (thinking text): output_item.added, content_part.added,
//     reasoning_text.delta..., reasoning_text.done, content_part.done, output_item.done
//   message item: output_item.added, content_part.added, output_text.delta..., output_text.done,
//     content_part.done, output_item.done
//   tool calls, emitted whole once generation ends and their arguments are validated:
//     output_item.added, function_call_arguments.delta/.done (or custom_tool_call_input.delta/.done),
//     output_item.done. A malformed or truncated call is never announced, so a client never sees
//     an item it could execute with broken arguments, and every announced item is closed.
//   response.completed | response.incomplete | response.failed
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

    private struct Reasoning {
        let index: Int
        let id: String
        var text = ""

        func part(_ text: String) -> [String: Any] { ["type": "reasoning_text", "text": text] }

        func item(status: String, includeContent: Bool) -> [String: Any] {
            ["type": "reasoning", "id": id, "status": status, "summary": [],
             "content": includeContent ? [part(text)] : []]
        }
    }

    private struct Call {
        let order: Int
        let callID: String
        let name: String
        let isCustom: Bool
        var arguments = ""

        func item(id: String, status: String, input: String = "") -> [String: Any] {
            var value: [String: Any] = [
                "id": id, "call_id": callID, "name": name, "status": status,
                "type": isCustom ? "custom_tool_call" : "function_call"
            ]
            if isCustom {
                value["input"] = input
            } else {
                value["arguments"] = status == "in_progress" ? "" : arguments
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
    private var reasoning: Reasoning?
    // Whitespace that arrives before any message text (typically the newlines between </think> and
    // a tool call) is held back, so it never becomes an empty message item.
    private var pendingWhitespace = ""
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

    private func itemID(_ prefix: String, _ index: Int) -> String { "\(prefix)_\(id.dropFirst(5))_\(index)" }

    func start() {
        event("response.created", ["response": response(status: "in_progress")])
        event("response.in_progress", ["response": response(status: "in_progress")])
    }

    @discardableResult
    func receive(_ delta: [String: Any]) -> Bool {
        if let text = delta["reasoning_content"] as? String, !text.isEmpty {
            appendReasoning(text)
        }
        if let text = delta["content"] as? String, !text.isEmpty {
            appendText(text)
        }
        for call in delta["tool_calls"] as? [[String: Any]] ?? [] {
            appendTool(call)
        }
        return connected
    }

    // MARK: reasoning (thinking text)

    private func appendReasoning(_ text: String) {
        pendingWhitespace = ""
        if reasoning == nil {
            finishText(status: "completed")
            let new = Reasoning(index: nextIndex, id: itemID("rs", nextIndex))
            nextIndex += 1
            reasoning = new
            event("response.output_item.added", ["output_index": new.index, "item": new.item(status: "in_progress", includeContent: false)])
            event("response.content_part.added", ["output_index": new.index, "item_id": new.id,
                                                  "content_index": 0, "part": new.part("")])
        }
        guard let index = reasoning?.index, let itemID = reasoning?.id else { return }
        reasoning?.text += text
        event("response.reasoning_text.delta", ["output_index": index, "item_id": itemID,
                                                "content_index": 0, "delta": text])
    }

    private func finishReasoning(status: String) {
        guard let reasoning else { return }
        self.reasoning = nil
        let fields: [String: Any] = ["output_index": reasoning.index, "item_id": reasoning.id, "content_index": 0]
        event("response.reasoning_text.done", fields.merging(["text": reasoning.text]) { _, new in new })
        event("response.content_part.done", fields.merging(["part": reasoning.part(reasoning.text)]) { _, new in new })
        let item = reasoning.item(status: status, includeContent: true)
        output[reasoning.index] = item
        event("response.output_item.done", ["output_index": reasoning.index, "item": item])
    }

    // MARK: message text

    private func appendText(_ text: String) {
        var text = text
        if message == nil {
            if text.allSatisfy({ $0.isWhitespace }) {
                pendingWhitespace += text
                return
            }
            text = pendingWhitespace + text
            pendingWhitespace = ""
            finishReasoning(status: "completed")
            let new = Message(index: nextIndex, id: itemID("msg", nextIndex))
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

    // MARK: tool calls (collected, emitted at finish)

    private func appendTool(_ delta: [String: Any]) {
        guard let index = delta["index"] as? Int, let function = delta["function"] as? [String: Any] else { return }
        if calls[index] == nil, let callID = delta["id"] as? String, let name = function["name"] as? String {
            // A name the client did not declare still goes out as a function call: the client can
            // answer it with an error output and the model can recover, instead of the whole
            // response failing.
            calls[index] = Call(order: calls.count, callID: callID, name: name,
                                isCustom: request.customNames.contains(name))
        }
        if let delta = function["arguments"] as? String, !delta.isEmpty {
            calls[index]?.arguments += delta
        }
    }

    func finish(reason: String, inputTokens: Int, outputTokens: Int, cachedTokens: Int,
                reasoningTokens: Int = 0, completedCalls: [[String: Any]]) -> [String: Any] {
        let status: String
        switch reason {
        case "stop": status = "completed"
        case "length": status = "incomplete"
        default: status = "failed"
        }
        let itemStatus = status == "completed" ? "completed" : "incomplete"
        finishReasoning(status: itemStatus)
        finishText(status: itemStatus)

        let completedIDs = Set(completedCalls.compactMap { $0["id"] as? String })
        let ordered = calls.values.sorted(by: { $0.order < $1.order })
        // Only expose complete, valid tool calls for execution. In particular the Chat parser can
        // synthesize a closing brace when generation hits its limit.
        let validated = ordered.compactMap { call -> (Call, String)? in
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
        if status == "completed" && !invalidTool {
            for (call, input) in validated {
                let index = nextIndex
                nextIndex += 1
                let itemID = itemID(call.isCustom ? "ctc" : "fc", index)
                event("response.output_item.added", ["output_index": index, "item": call.item(id: itemID, status: "in_progress")])
                let fields: [String: Any] = ["output_index": index, "item_id": itemID]
                if call.isCustom {
                    event("response.custom_tool_call_input.delta", fields.merging(["delta": input]) { _, new in new })
                    event("response.custom_tool_call_input.done", fields.merging(["input": input]) { _, new in new })
                } else {
                    event("response.function_call_arguments.delta", fields.merging(["delta": call.arguments]) { _, new in new })
                    event("response.function_call_arguments.done",
                          fields.merging(["arguments": call.arguments, "name": call.name]) { _, new in new })
                }
                let item = call.item(id: itemID, status: "completed", input: input)
                output[index] = item
                event("response.output_item.done", ["output_index": index, "item": item])
            }
        }
        let finalStatus = status == "completed" && invalidTool ? "failed" : status
        var result = response(status: finalStatus)
        result["usage"] = ["input_tokens": inputTokens, "output_tokens": outputTokens,
                           "total_tokens": inputTokens + outputTokens,
                           "input_tokens_details": ["cached_tokens": cachedTokens],
                           "output_tokens_details": ["reasoning_tokens": min(reasoningTokens, outputTokens)]]
        if finalStatus == "incomplete" {
            result["incomplete_details"] = ["reason": "max_output_tokens"]
        } else if finalStatus == "failed" {
            result["error"] = ["code": "server_error",
                               "message": invalidTool ? "The model produced a malformed tool call." : "Generation failed: \(reason)."]
        } else {
            result["completed_at"] = Int(Date().timeIntervalSince1970)
        }
        event("response.\(finalStatus)", ["response": result])
        return result
    }
}
