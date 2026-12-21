import Foundation

@main
struct ResponsesAPITests {
    static func main() throws {
        let tools: [[String: Any]] = [
            ["type": "function", "name": "read_file", "parameters": ["type": "object"]],
            ["type": "custom", "name": "apply_patch", "description": "Apply an edit."]
        ]
        let request = try ResponsesRequest([
            "instructions": "Use the local workspace.",
            "stream": true,
            "max_output_tokens": 100,
            "tools": tools,
            "input": [
                ["role": "user", "content": [["type": "input_text", "text": "Fix the test."]]],
                ["type": "function_call", "name": "read_file", "call_id": "call_previous", "arguments": "{}"],
                ["type": "function_call_output", "call_id": "call_previous", "output": "file text"],
                ["type": "custom_tool_call", "name": "apply_patch", "call_id": "call_patch", "input": "patch text"],
                ["type": "custom_tool_call_output", "call_id": "call_patch", "output": "applied"]
            ]
        ])
        let messages = request.generationBody["messages"] as? [[String: Any]] ?? []
        precondition(messages.count == 6)
        precondition(messages[0]["role"] as? String == "system")
        precondition(messages[1]["content"] as? String == "Fix the test.")
        precondition(messages[3]["tool_call_id"] as? String == "call_previous")
        precondition(messages[5]["tool_call_id"] as? String == "call_patch")
        precondition(request.generationBody["max_completion_tokens"] as? Int == 100)
        precondition(request.functionNames == ["read_file"] && request.customNames == ["apply_patch"])

        var events: [[String: Any]] = []
        let stream = ResponsesOutput(id: "resp_test", model: "local", created: 1, request: request) { frame in
            let lines = String(decoding: frame, as: UTF8.self).split(separator: "\n")
            let data = Data(lines[1].dropFirst(6).utf8)
            guard let event = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                preconditionFailure("Invalid SSE frame")
            }
            precondition(lines[0] == "event: \(event["type"] as? String ?? "")")
            precondition(event["sequence_number"] as? Int == events.count)
            events.append(event)
            return true
        }
        stream.start()
        stream.receive(["content": "Reading"])
        precondition(events.last?["type"] as? String == "response.output_text.delta")
        stream.receive(toolDelta(index: 0, id: "call_read", name: "read_file", arguments: "{"))
        stream.receive(toolDelta(index: 0, arguments: "\"path\":\"file\"}"))
        precondition(events.last?["type"] as? String == "response.function_call_arguments.delta")
        stream.receive(toolDelta(index: 1, id: "call_edit", name: "apply_patch", arguments: "{\"input\":\"patch\\ntext\"}"))
        let result = stream.finish(reason: "stop", inputTokens: 20, outputTokens: 10, cachedTokens: 5,
                                   completedCalls: [["id": "call_read"], ["id": "call_edit"]])
        let items = result["output"] as? [[String: Any]] ?? []
        precondition(items.count == 3)
        precondition(items[1]["call_id"] as? String == "call_read")
        precondition(items[1]["arguments"] as? String == "{\"path\":\"file\"}")
        precondition(items[2]["type"] as? String == "custom_tool_call")
        precondition(items[2]["input"] as? String == "patch\ntext")
        precondition(events.last?["type"] as? String == "response.completed")
        precondition(events.contains { $0["type"] as? String == "response.custom_tool_call_input.done" })

        for (reason, expected) in [("length", "incomplete"), ("stop", "failed")] {
            let output = ResponsesOutput(id: "resp_short", model: "local", created: 1, request: request, send: nil)
            output.receive(toolDelta(index: 0, id: "call_partial", name: "read_file", arguments: "{"))
            let result = output.finish(reason: reason, inputTokens: 5, outputTokens: 1, cachedTokens: 0,
                                       completedCalls: [["id": "call_partial"]])
            precondition(result["status"] as? String == expected)
            precondition((result["output"] as? [[String: Any]])?.isEmpty == true)
        }

        for body: [String: Any] in [["previous_response_id": "resp_previous"], ["store": true],
                                     ["max_output_tokens": -1], ["tool_choice": "required"]] {
            var input = body
            input["input"] = "test"
            do {
                _ = try ResponsesRequest(input)
                preconditionFailure("Unsupported request accepted")
            } catch is ResponsesRequest.Invalid {}
        }
        print("Responses request translation, streaming, tool calls, and terminal states passed.")
    }

    private static func toolDelta(index: Int, id: String? = nil, name: String? = nil,
                                  arguments: String) -> [String: Any] {
        var function: [String: Any] = ["arguments": arguments]
        function["name"] = name
        var call: [String: Any] = ["index": index, "function": function]
        call["id"] = id
        return ["tool_calls": [call]]
    }
}
