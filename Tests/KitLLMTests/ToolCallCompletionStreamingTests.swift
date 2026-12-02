import Foundation
import Testing
@testable import KitLLM

/// 流式工具调用在**参数刚完整**时就要向下游发一次通知（#1318）。
///
/// AgentLoop 依赖这次通知在模型响应结束前提前执行只读工具。通知必须：
/// - 携带完整的 `(id, name, arguments)`；
/// - 每个调用只发一次；
/// - 参数尚未完整时绝不提前发。
@Suite("流式工具调用参数完整通知")
struct ToolCallCompletionStreamingTests {

    private final class Recorder: @unchecked Sendable {
        private let lock = NSLock()
        private var chunks: [LLMStreamChunk] = []

        func record(_ chunk: LLMStreamChunk) {
            lock.lock()
            chunks.append(chunk)
            lock.unlock()
        }

        var toolCallBatches: [[LLMToolCall]] {
            lock.lock()
            defer { lock.unlock() }
            return chunks.compactMap { $0.toolCalls }
        }
    }

    private func consumeAll(
        _ chunks: [StreamChunk],
        recorder: Recorder
    ) async throws -> LLMResponse {
        let accumulator = StreamingAccumulator()
        for chunk in chunks {
            _ = await accumulator.consume(chunk) { recorder.record($0) }
        }
        _ = await accumulator.consume(StreamChunk(isDone: true)) { recorder.record($0) }
        return try await accumulator.finish(model: "test-model")
    }

    @Test("Anthropic 分片参数拼完整后发出一次通知")
    func anthropicPartialJSONEmitsOnceWhenComplete() async throws {
        let recorder = Recorder()
        let response = try await consumeAll([
            StreamChunk(
                toolCalls: [ToolCall(id: "toolu_1", name: "read_file", arguments: "{}")],
                toolCallIndex: 1,
                eventType: .contentBlockStart
            ),
            StreamChunk(
                partialJson: "{\"path\":\"",
                toolCallIndex: 1,
                eventType: .inputJsonDelta
            ),
            StreamChunk(
                partialJson: "a.txt\"}",
                toolCallIndex: 1,
                eventType: .inputJsonDelta
            ),
            StreamChunk(toolCallIndex: 1, eventType: .contentBlockStop),
        ], recorder: recorder)

        let batches = recorder.toolCallBatches
        #expect(batches.count == 1, "应恰好发出一次参数完整通知，实际 \(batches.count)")
        #expect(batches.first?.first?.id == "toolu_1")
        #expect(batches.first?.first?.name == "read_file")
        #expect(batches.first?.first?.arguments == #"{"path":"a.txt"}"#)
        #expect(response.toolCalls?.first?.arguments == #"{"path":"a.txt"}"#)
    }

    @Test("OpenAI 分片参数拼完整后发出一次通知")
    func openAIFragmentsEmitOnceWhenComplete() async throws {
        let recorder = Recorder()
        _ = try await consumeAll([
            StreamChunk(
                toolCalls: [ToolCall(id: "call_1", name: "read_file", arguments: "")],
                toolCallIndex: 0,
                eventType: .textDelta
            ),
            StreamChunk(
                toolCalls: [ToolCall(id: "", name: "", arguments: "{\"path\":\"")],
                toolCallIndex: 0,
                eventType: .textDelta
            ),
            StreamChunk(
                toolCalls: [ToolCall(id: "", name: "", arguments: "a.txt\"}")],
                toolCallIndex: 0,
                eventType: .textDelta
            ),
        ], recorder: recorder)

        let batches = recorder.toolCallBatches
        #expect(batches.count == 1, "应恰好发出一次参数完整通知，实际 \(batches.count)")
        #expect(batches.first?.first?.id == "call_1")
        #expect(batches.first?.first?.name == "read_file")
        #expect(batches.first?.first?.arguments == #"{"path":"a.txt"}"#)
    }

    @Test("无参调用在 content_block_stop 时发出通知")
    func zeroArgumentCallEmitsOnBlockStop() async throws {
        let recorder = Recorder()
        _ = try await consumeAll([
            StreamChunk(
                toolCalls: [ToolCall(id: "toolu_2", name: "list_tools", arguments: "{}")],
                toolCallIndex: 2,
                eventType: .contentBlockStart
            ),
            StreamChunk(toolCallIndex: 2, eventType: .contentBlockStop),
        ], recorder: recorder)

        let batches = recorder.toolCallBatches
        #expect(batches.count == 1)
        #expect(batches.first?.first?.name == "list_tools")
        #expect(batches.first?.first?.arguments == "{}")
    }

    @Test("参数未完整时不发通知")
    func incompleteArgumentsAreNotEmitted() async throws {
        let recorder = Recorder()
        _ = try await consumeAll([
            StreamChunk(
                toolCalls: [ToolCall(id: "toolu_3", name: "read_file", arguments: "{}")],
                toolCallIndex: 3,
                eventType: .contentBlockStart
            ),
            StreamChunk(
                partialJson: "{\"path\":\"",
                toolCallIndex: 3,
                eventType: .inputJsonDelta
            ),
        ], recorder: recorder)

        #expect(recorder.toolCallBatches.isEmpty, "不完整参数的调用不得提前通知")
    }

    @Test("文本块停止不会误发工具通知")
    func textBlockStopEmitsNothing() async throws {
        let recorder = Recorder()
        _ = try await consumeAll([
            StreamChunk(content: "hello", eventType: .textDelta),
            StreamChunk(toolCallIndex: 0, eventType: .contentBlockStop),
        ], recorder: recorder)

        #expect(recorder.toolCallBatches.isEmpty)
    }

    @Test("参数完整后的尾随分片不会重复通知")
    func trailingFragmentsDoNotDuplicate() async throws {
        let recorder = Recorder()
        _ = try await consumeAll([
            StreamChunk(
                partialJson: #"{"path":"a.txt"}"#,
                toolCallIndex: 0,
                eventType: .inputJsonDelta
            ),
            StreamChunk(
                toolCalls: [ToolCall(id: "call_1", name: "read_file", arguments: "")],
                toolCallIndex: 0,
                eventType: .contentBlockDelta
            ),
            StreamChunk(toolCallIndex: 0, eventType: .contentBlockStop),
        ], recorder: recorder)

        #expect(recorder.toolCallBatches.count == 1)
    }
}
