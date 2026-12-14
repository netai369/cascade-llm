//! Anthropic Messages API compatibility layer (`/v1/messages`).
//!
//! Inbound Anthropic requests are translated into the gateway's internal
//! OpenAI chat-completions shape, routed through the existing three-condition
//! dispatcher, and the upstream OpenAI response is translated back into the
//! Anthropic Messages response shape (including the SSE event protocol).

use crate::state::GatewayState;
use crate::types::*;
use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
};
use futures_util::{stream, Stream, StreamExt};
use http_body_util::BodyExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// ============================================================================
// Request types (tolerant: content blocks stay as raw JSON)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<Value>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

// ============================================================================
// Anthropic -> OpenAI (internal) translation
// ============================================================================

fn message(role: &str, content: Option<MessageContent>) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content,
        ..Default::default()
    }
}

fn text_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                    b.get("text").and_then(|t| t.as_str()).map(str::to_string)
                } else {
                    b.as_str().map(str::to_string)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn system_text(system: &Value) -> String {
    text_of(system)
}

fn parts_to_content(parts: Vec<MessageContentPart>) -> Option<MessageContent> {
    if parts.is_empty() {
        return None;
    }
    if parts.len() == 1 {
        if let MessageContentPart::Text { text } = &parts[0] {
            return Some(MessageContent::Text(text.clone()));
        }
    }
    Some(MessageContent::Parts(parts))
}

fn image_part(block: &Value) -> Option<MessageContentPart> {
    let source = block.get("source")?;
    let url = match source
        .get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("base64")
    {
        "base64" => {
            let media = source
                .get("media_type")
                .and_then(|m| m.as_str())
                .unwrap_or("image/png");
            let data = source.get("data").and_then(|d| d.as_str())?;
            format!("data:{};base64,{}", media, data)
        }
        "url" => source.get("url").and_then(|u| u.as_str())?.to_string(),
        _ => return None,
    };
    Some(MessageContentPart::ImageUrl {
        image_url: ImageUrlTarget {
            url,
            ..Default::default()
        },
    })
}

fn tool_use_entry(block: &Value) -> Option<Value> {
    let name = block.get("name").and_then(|n| n.as_str())?;
    let id = block
        .get("id")
        .and_then(|i| i.as_str())
        .unwrap_or("toolu_cascade");
    let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
    let arguments = if input.is_string() {
        input.as_str().unwrap_or("{}").to_string()
    } else {
        serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string())
    };
    Some(json!({
        "id": id,
        "type": "function",
        "function": { "name": name, "arguments": arguments }
    }))
}

fn document_part(block: &Value) -> Option<MessageContentPart> {
    let source = block.get("source")?;
    let title = block.get("title").and_then(|t| t.as_str());
    match source.get("type").and_then(|t| t.as_str()).unwrap_or("") {
        "text" => {
            let text = source
                .get("data")
                .or_else(|| source.get("text"))
                .and_then(|d| d.as_str())?;
            let formatted = match title {
                Some(t) if !t.is_empty() => format!("[Document: {}]\n{}", t, text),
                _ => text.to_string(),
            };
            Some(MessageContentPart::Text { text: formatted })
        }
        "content" => {
            let content = source.get("content")?;
            let text = text_of(content);
            if text.is_empty() {
                None
            } else {
                Some(MessageContentPart::Text { text })
            }
        }
        "base64" => {
            let media = source
                .get("media_type")
                .and_then(|m| m.as_str())
                .unwrap_or("application/pdf");
            let data = source.get("data").and_then(|d| d.as_str())?;
            Some(MessageContentPart::File {
                file: json!({
                    "file_data": format!("data:{};base64,{}", media, data),
                    "filename": title.unwrap_or("document.pdf"),
                }),
            })
        }
        "url" => {
            let url = source.get("url").and_then(|u| u.as_str())?;
            Some(MessageContentPart::File {
                file: json!({
                    "url": url,
                    "filename": title.unwrap_or("document"),
                }),
            })
        }
        _ => None,
    }
}

fn tool_result_content(
    content: Option<&Value>,
    is_error: bool,
    extra_images: &mut Vec<MessageContentPart>,
) -> String {
    let mut text = match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut texts = Vec::new();
            for item in items {
                match item.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            texts.push(t.to_string());
                        }
                    }
                    Some("image") => {
                        if let Some(img) = image_part(item) {
                            extra_images.push(img);
                        }
                    }
                    Some("document") => {
                        if let Some(MessageContentPart::Text { text }) = document_part(item) {
                            texts.push(text);
                        }
                    }
                    _ => {
                        if let Some(s) = item.as_str() {
                            texts.push(s.to_string());
                        }
                    }
                }
            }
            texts.join("\n")
        }
        Some(other) => text_of(other),
        None => String::new(),
    };
    if is_error {
        if text.is_empty() {
            text = "[TOOL ERROR]".to_string();
        } else {
            text = format!("[TOOL ERROR] {}", text);
        }
    }
    text
}

fn convert_blocks(role: &str, blocks: &[Value], out: &mut Vec<ChatMessage>) {
    if role == "assistant" {
        let mut parts: Vec<MessageContentPart> = Vec::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        for block in blocks {
            match block.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                        parts.push(MessageContentPart::Text {
                            text: text.to_string(),
                        });
                    }
                }
                Some("tool_use") => {
                    if let Some(entry) = tool_use_entry(block) {
                        tool_calls.push(entry);
                    }
                }
                Some("image") => {
                    if let Some(part) = image_part(block) {
                        parts.push(part);
                    }
                }
                // `thinking` / `redacted_thinking` blocks in multi-turn history
                // are skipped cleanly rather than injected as visible assistant text.
                _ => {}
            }
        }
        let content = parts_to_content(parts);
        if tool_calls.is_empty() {
            if let Some(content) = content {
                out.push(message("assistant", Some(content)));
            }
        } else {
            let mut msg = message("assistant", content);
            msg.tool_calls = Some(Value::Array(tool_calls));
            out.push(msg);
        }
        return;
    }

    // user (and any other role): tool_result blocks become OpenAI `tool`
    // messages; text/image/document blocks (and images extracted from
    // tool_result) become a single user message.
    let mut parts: Vec<MessageContentPart> = Vec::new();
    for block in blocks {
        match block.get("type").and_then(|t| t.as_str()) {
            Some("tool_result") => {
                let tool_use_id = block
                    .get("tool_use_id")
                    .and_then(|i| i.as_str())
                    .unwrap_or_default();
                let is_error = block
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let content = tool_result_content(block.get("content"), is_error, &mut parts);
                let mut msg = message("tool", Some(MessageContent::Text(content)));
                msg.tool_call_id = Some(tool_use_id.to_string());
                out.push(msg);
            }
            Some("text") => {
                if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                    parts.push(MessageContentPart::Text {
                        text: text.to_string(),
                    });
                }
            }
            Some("image") => {
                if let Some(part) = image_part(block) {
                    parts.push(part);
                }
            }
            Some("document") => {
                if let Some(part) = document_part(block) {
                    parts.push(part);
                }
            }
            _ => {}
        }
    }
    if let Some(content) = parts_to_content(parts) {
        out.push(message(role, Some(content)));
    }
}

fn convert_tools(tools: &[Value]) -> Value {
    Value::Array(
        tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name").and_then(|n| n.as_str())?;
                let description = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
                let parameters = t
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                Some(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters
                    }
                }))
            })
            .collect(),
    )
}

fn convert_tool_choice(choice: &Value) -> Value {
    match choice.get("type").and_then(|t| t.as_str()) {
        Some("auto") => json!("auto"),
        Some("any") => json!("required"),
        Some("none") => json!("none"),
        Some("tool") => {
            let name = choice.get("name").and_then(|n| n.as_str()).unwrap_or("");
            json!({"type": "function", "function": { "name": name }})
        }
        _ => json!("auto"),
    }
}

/// Translate an Anthropic Messages request into the gateway's internal
/// OpenAI chat-completions request.
pub fn to_openai_request(req: &AnthropicMessagesRequest) -> ChatCompletionRequest {
    let mut messages: Vec<ChatMessage> = Vec::new();

    if let Some(system) = &req.system {
        let text = system_text(system);
        if !text.is_empty() {
            messages.push(message("system", Some(MessageContent::Text(text))));
        }
    }

    for msg in &req.messages {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        match msg.get("content") {
            Some(Value::String(s)) => {
                messages.push(message(role, Some(MessageContent::Text(s.clone()))));
            }
            Some(Value::Array(blocks)) => convert_blocks(role, blocks, &mut messages),
            _ => {}
        }
    }

    let stop = req
        .stop_sequences
        .as_ref()
        .filter(|s| !s.is_empty())
        .map(|s| serde_json::to_value(s).unwrap_or(Value::Null));

    let user = req
        .metadata
        .as_ref()
        .and_then(|m| m.get("user_id"))
        .and_then(|u| u.as_str())
        .map(str::to_string);

    let mut metadata_map = req
        .metadata
        .as_ref()
        .and_then(|m| m.as_object())
        .cloned()
        .unwrap_or_default();
    if req.top_p.is_some() || req.top_k.is_some() {
        let mut sampling = serde_json::Map::new();
        if let Some(tp) = req.top_p {
            sampling.insert("top_p".to_string(), json!(tp));
        }
        if let Some(tk) = req.top_k {
            sampling.insert("top_k".to_string(), json!(tk));
        }
        metadata_map.insert("_cascade_sampling".to_string(), Value::Object(sampling));
    }
    let metadata = if metadata_map.is_empty() {
        None
    } else {
        Some(Value::Object(metadata_map))
    };

    ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        stream: req.stream,
        temperature: req.temperature,
        max_tokens: req.max_tokens.or(Some(4096)),
        tools: req
            .tools
            .as_deref()
            .filter(|t| !t.is_empty())
            .map(convert_tools),
        tool_choice: req.tool_choice.as_ref().map(convert_tool_choice),
        user,
        stop,
        metadata,
        // The Anthropic stream converter reads the terminal usage chunk for
        // `message_delta.usage`, so it always opts in upstream (the client here
        // never sees OpenAI frames, only the translated Anthropic events).
        stream_options: if req.stream.unwrap_or(false) {
            Some(serde_json::json!({"include_usage": true}))
        } else {
            None
        },
        ..Default::default()
    }
}

// ============================================================================
// OpenAI -> Anthropic response translation
// ============================================================================

fn map_finish(finish: Option<&str>) -> &'static str {
    match finish {
        Some("length") => "max_tokens",
        Some("tool_calls") | Some("function_call") => "tool_use",
        Some("content_filter") => "end_turn",
        _ => "end_turn",
    }
}

/// Translate a normalized OpenAI chat-completion response into the Anthropic
/// Messages response shape.
pub fn to_anthropic_response(openai: &Value, requested_model: &str, message_id: &str) -> Value {
    let choice = openai
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first());
    let message = choice.and_then(|c| c.get("message"));

    let mut content: Vec<Value> = Vec::new();
    let reasoning = message
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(|c| c.as_str())
        .unwrap_or("");
    if !reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": reasoning}));
    }

    let text = message
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("");
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
    }

    if let Some(tool_calls) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(|t| t.as_array())
    {
        for tc in tool_calls {
            let id = tc
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or("toolu_cascade");
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");
            let args = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("{}");
            let input = serde_json::from_str::<Value>(args).unwrap_or_else(|_| json!({}));
            content.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input
            }));
        }
    }

    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }

    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|f| f.as_str());
    let usage = openai.get("usage");
    let input_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    json!({
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content,
        "stop_reason": map_finish(finish),
        "stop_sequence": Value::Null,
        "usage": { "input_tokens": input_tokens, "output_tokens": output_tokens }
    })
}

// ============================================================================
// Streaming: OpenAI SSE -> Anthropic SSE event protocol
// ============================================================================

struct AnthropicStream<S> {
    inner: Pin<Box<S>>,
    buffer: Vec<u8>,
    model: String,
    message_id: String,
    next_block_index: i64,
    open_text_index: Option<i64>,
    open_thinking_index: Option<i64>,
    tool_blocks: HashMap<i64, i64>,
    open_tool_indices: Vec<i64>,
    stop_reason: Option<String>,
    output_tokens: u64,
    input_tokens: u64,
    done: bool,
    pending: VecDeque<Bytes>,
}

impl<S> AnthropicStream<S>
where
    S: Stream<Item = Result<Bytes, axum::Error>> + Send + 'static,
{
    fn new(inner: S, model: String, message_id: String, estimated_input_tokens: u64) -> Self {
        let mut state = Self {
            inner: Box::pin(inner),
            buffer: Vec::new(),
            model,
            message_id,
            next_block_index: 0,
            open_text_index: None,
            open_thinking_index: None,
            tool_blocks: HashMap::new(),
            open_tool_indices: Vec::new(),
            stop_reason: None,
            output_tokens: 0,
            input_tokens: estimated_input_tokens,
            done: false,
            pending: VecDeque::new(),
        };
        let start = json!({
            "type": "message_start",
            "message": {
                "id": state.message_id,
                "type": "message",
                "role": "assistant",
                "model": state.model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": { "input_tokens": state.input_tokens, "output_tokens": 0 }
            }
        });
        state.emit(start);
        state
    }

    fn emit(&mut self, event: Value) {
        let name = event
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("message");
        let data = serde_json::to_string(&event).unwrap_or_default();
        self.pending
            .push_back(Bytes::from(format!("event: {}\ndata: {}\n\n", name, data)));
    }

    fn close_text_block(&mut self) {
        if let Some(idx) = self.open_text_index.take() {
            self.emit(json!({ "type": "content_block_stop", "index": idx }));
        }
    }

    fn close_thinking_block(&mut self) {
        if let Some(idx) = self.open_thinking_index.take() {
            self.emit(json!({ "type": "content_block_stop", "index": idx }));
        }
    }

    fn close_tool_blocks(&mut self) {
        if self.open_tool_indices.is_empty() {
            return;
        }
        let indices = std::mem::take(&mut self.open_tool_indices);
        self.tool_blocks.clear();
        for idx in indices {
            self.emit(json!({ "type": "content_block_stop", "index": idx }));
        }
    }

    fn close_all_blocks(&mut self) {
        self.close_thinking_block();
        self.close_text_block();
        self.close_tool_blocks();
    }

    fn open_thinking_block(&mut self) -> i64 {
        if let Some(idx) = self.open_thinking_index {
            return idx;
        }
        self.close_text_block();
        self.close_tool_blocks();
        let idx = self.next_block_index;
        self.next_block_index += 1;
        self.open_thinking_index = Some(idx);
        self.emit(json!({
            "type": "content_block_start",
            "index": idx,
            "content_block": { "type": "thinking", "thinking": "" }
        }));
        idx
    }

    fn open_text_block(&mut self) -> i64 {
        if let Some(idx) = self.open_text_index {
            return idx;
        }
        self.close_thinking_block();
        self.close_tool_blocks();
        let idx = self.next_block_index;
        self.next_block_index += 1;
        self.open_text_index = Some(idx);
        self.emit(json!({
            "type": "content_block_start",
            "index": idx,
            "content_block": { "type": "text", "text": "" }
        }));
        idx
    }

    fn process(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
        while let Some(frame) = pop_sse_frame(&mut self.buffer) {
            self.handle_frame(&frame);
        }
    }

    fn handle_frame(&mut self, frame: &str) {
        let data_lines: Vec<&str> = frame
            .lines()
            .filter_map(|line| line.strip_prefix("data:").map(str::trim))
            .filter(|d| !d.is_empty())
            .collect();
        if data_lines.is_empty() {
            return;
        }
        if data_lines.len() == 1 {
            self.handle_data_payload(data_lines[0]);
            return;
        }
        // Standard SSE joins multiple `data:` lines within one event with `\n`.
        // If that is not valid JSON (e.g. unframed EOF lines concatenated),
        // fall back to processing each `data:` line individually.
        let joined = data_lines.join("\n");
        if joined == "[DONE]" {
            self.finish();
            return;
        }
        if let Ok(chunk) = serde_json::from_str::<Value>(&joined) {
            self.handle_chunk(&chunk);
            return;
        }
        for line in data_lines {
            self.handle_data_payload(line);
        }
    }

    fn handle_data_payload(&mut self, data: &str) {
        if data.is_empty() {
            return;
        }
        if data == "[DONE]" {
            self.finish();
            return;
        }
        if let Ok(chunk) = serde_json::from_str::<Value>(data) {
            self.handle_chunk(&chunk);
        }
    }

    fn handle_chunk(&mut self, chunk: &Value) {
        if let Some(usage) = chunk.get("usage") {
            if let Some(v) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                self.input_tokens = v;
            }
            if let Some(v) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                self.output_tokens = v;
            }
        }

        let Some(choice) = chunk
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
        else {
            return;
        };

        if let Some(fr) = choice.get("finish_reason").and_then(|f| f.as_str()) {
            self.stop_reason = Some(map_finish(Some(fr)).to_string());
        }

        let Some(delta) = choice.get("delta") else {
            return;
        };

        if let Some(thinking) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(|c| c.as_str())
        {
            if !thinking.is_empty() {
                let index = self.open_thinking_block();
                self.emit(json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": { "type": "thinking_delta", "thinking": thinking }
                }));
            }
        }

        if let Some(content) = delta.get("content").and_then(|c| c.as_str()) {
            if !content.is_empty() {
                let index = self.open_text_block();
                self.emit(json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": { "type": "text_delta", "text": content }
                }));
            }
        }

        if let Some(tool_calls) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            self.close_thinking_block();
            self.close_text_block();
            for tc in tool_calls {
                let idx = tc.get("index").and_then(|i| i.as_i64()).unwrap_or(0);
                let args = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                    .unwrap_or("");

                // Track parallel open tool blocks by OpenAI tool index so
                // interleaved tool_calls never emit deltas after stop.
                let block_idx = if let Some(&existing) = self.tool_blocks.get(&idx) {
                    existing
                } else {
                    let block_idx = self.next_block_index;
                    self.next_block_index += 1;
                    self.tool_blocks.insert(idx, block_idx);
                    self.open_tool_indices.push(block_idx);
                    let id = tc
                        .get("id")
                        .and_then(|i| i.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("toolu_{}", block_idx));
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .unwrap_or("");
                    self.emit(json!({
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {}
                        }
                    }));
                    block_idx
                };

                if !args.is_empty() {
                    self.emit(json!({
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": { "type": "input_json_delta", "partial_json": args }
                    }));
                }
            }
        }
    }

    fn finish(&mut self) {
        if self.done {
            return;
        }
        if !self.buffer.is_empty() {
            let leftover = String::from_utf8_lossy(&self.buffer).to_string();
            self.buffer.clear();
            self.handle_frame(&leftover);
        }
        self.close_all_blocks();
        let stop_reason = self
            .stop_reason
            .clone()
            .unwrap_or_else(|| "end_turn".to_string());
        self.emit(json!({
            "type": "message_delta",
            "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens
            }
        }));
        self.emit(json!({ "type": "message_stop" }));
        self.done = true;
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

pub(crate) fn pop_sse_frame(buffer: &mut Vec<u8>) -> Option<String> {
    let lf = find_subslice(buffer, b"\n\n").map(|pos| (pos, 2));
    let crlf = find_subslice(buffer, b"\r\n\r\n").map(|pos| (pos, 4));
    let (pos, delim_len) = match (lf, crlf) {
        (Some(a), Some(b)) => {
            if a.0 <= b.0 {
                a
            } else {
                b
            }
        }
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    let frame: Vec<u8> = buffer.drain(..pos + delim_len).collect();
    Some(String::from_utf8_lossy(&frame[..pos]).to_string())
}

fn stream_openai_to_anthropic<S>(
    inner: S,
    model: String,
    message_id: String,
    estimated_input_tokens: u64,
) -> impl Stream<Item = Result<Bytes, axum::Error>>
where
    S: Stream<Item = Result<Bytes, axum::Error>> + Send + 'static,
{
    let state = AnthropicStream::new(inner, model, message_id, estimated_input_tokens);
    stream::unfold(state, |mut st| async move {
        loop {
            if let Some(out) = st.pending.pop_front() {
                return Some((Ok(out), st));
            }
            if st.done {
                return None;
            }
            match st.inner.next().await {
                Some(Ok(chunk)) => st.process(&chunk),
                Some(Err(e)) => {
                    st.done = true;
                    return Some((Err(e), st));
                }
                None => st.finish(),
            }
        }
    })
}

// ============================================================================
// Handlers
// ============================================================================

static MESSAGE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_message_id() -> String {
    let n = MESSAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = chrono::Utc::now().timestamp_millis();
    format!("msg_{:x}{:04x}", ts, (n & 0xffff) as u16)
}

fn json_body(value: Value, status: StatusCode) -> Response {
    let mut resp = Response::new(Body::from(value.to_string()));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static("application/json"));
    resp
}

fn anthropic_error(status: StatusCode, err_type: &str, message: &str) -> Response {
    json_body(
        json!({"type": "error", "error": { "type": err_type, "message": message }}),
        status,
    )
}

fn copy_cascade_headers(dst: &mut HeaderMap, src: &HeaderMap) {
    for (k, v) in src.iter() {
        let name = k.as_str();
        if name.starts_with("x-cascade") || name == "x-model-name" || name == "x-confidence" {
            dst.insert(k.clone(), v.clone());
        }
    }
}

async fn parse_request(
    req: Request<Body>,
) -> Result<(AnthropicMessagesRequest, HeaderMap), Response> {
    let headers = req.headers().clone();
    let bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return Err(anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "Invalid request body",
            ))
        }
    };
    match serde_json::from_slice::<AnthropicMessagesRequest>(&bytes) {
        Ok(r) => Ok((r, headers)),
        Err(e) => Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("Invalid JSON: {}", e),
        )),
    }
}

fn anthropic_error_type_for_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ => "api_error",
    }
}

/// Estimates input tokens (~4 chars/token + ~1000 tokens per image) across
/// system prompts, all messages, tool calls, and tool schemas.
pub fn estimate_input_tokens(req: &ChatCompletionRequest) -> u64 {
    let mut chars: u64 = 0;
    let mut image_tokens: u64 = 0;

    for m in &req.messages {
        chars += m.role.chars().count() as u64;
        if let Some(name) = &m.name {
            chars += name.chars().count() as u64;
        }
        if let Some(id) = &m.tool_call_id {
            chars += id.chars().count() as u64;
        }
        if let Some(tc) = &m.tool_calls {
            chars += tc.to_string().chars().count() as u64;
        }
        match &m.content {
            Some(MessageContent::Text(t)) => {
                chars += t.chars().count() as u64;
            }
            Some(MessageContent::Parts(parts)) => {
                for p in parts {
                    match p {
                        MessageContentPart::Text { text } => {
                            chars += text.chars().count() as u64;
                        }
                        MessageContentPart::ImageUrl { .. } => {
                            image_tokens += 1000;
                        }
                        MessageContentPart::InputAudio { .. } => {
                            image_tokens += 250;
                        }
                        MessageContentPart::File { file } => {
                            chars += file.to_string().chars().count().min(16_000) as u64;
                        }
                        MessageContentPart::Other(value) => {
                            chars += value.to_string().chars().count().min(16_000) as u64;
                        }
                    }
                }
            }
            None => {}
        }
    }
    for schema in [
        &req.tools,
        &req.tool_choice,
        &req.functions,
        &req.function_call,
    ]
    .into_iter()
    .flatten()
    {
        chars += schema.to_string().chars().count() as u64;
    }

    (chars / 4 + image_tokens).max(1)
}

/// POST /v1/messages — Anthropic Messages API.
pub async fn messages(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    let (areq, mut headers) = match parse_request(req).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let origin = headers
        .get("x-request-origin")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("anthropic")
        .to_string();
    state.metrics.record_request_origin(&origin);
    let tier = headers
        .get("x-tier")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("standard")
        .to_string();

    let permit = match state.tenant_limiter.acquire(&headers).await {
        Ok(permit) => permit,
        Err(rej) => {
            let mut resp = anthropic_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                &format!(
                    "Too many concurrent requests for this organisation; retry after {}s",
                    rej.retry_after_secs
                ),
            );
            if let Ok(v) = HeaderValue::from_str(&rej.retry_after_secs.to_string()) {
                resp.headers_mut().insert("retry-after", v);
            }
            return resp;
        }
    };

    let is_streaming = areq.stream.unwrap_or(false);
    let requested_model = areq.model.clone();
    let message_id = new_message_id();
    let mut openai_req = to_openai_request(&areq);
    let estimated_input_tokens = estimate_input_tokens(&openai_req);

    // Route Anthropic discovery aliases (`claude-netai-aux` / `*-aux`,
    // `claude-netai-main` / `*-main`) to their intended roles unless the caller
    // already supplied an explicit routing header.
    let lower_model = requested_model.trim().to_ascii_lowercase();
    if lower_model == "claude-netai-aux"
        || lower_model.ends_with("-aux")
        || lower_model.ends_with("-small")
    {
        if !headers.contains_key("x-cascade-route") {
            headers.insert("x-cascade-route", HeaderValue::from_static("auxiliary"));
        }
        if openai_req.route_hint.is_none() {
            openai_req.route_hint = Some("auxiliary".to_string());
        }
    } else if (lower_model == "claude-netai-main" || lower_model.ends_with("-main"))
        && openai_req.route_hint.is_none()
        && !headers.contains_key("x-cascade-route")
    {
        openai_req.route_hint = Some("inference".to_string());
    }

    // Anthropic clients send Claude model ids (`claude-*` / `anthropic*`), which
    // local / generic backends do not know; rewrite those to the unified gateway
    // identity, while preserving explicit non-Claude model names.
    let is_claude_alias = lower_model.is_empty()
        || lower_model.starts_with("claude")
        || lower_model.starts_with("anthropic");
    if is_claude_alias && !state.config.cascade_model_name.is_empty() {
        openai_req.model = state.config.cascade_model_name.clone();
    }

    match state
        .route_request_with_fallback(openai_req, is_streaming, &tier, &headers, &origin)
        .await
    {
        Ok((hdrs, body)) => {
            let body = crate::tenant_limit::guard_response_body(body, permit);
            if is_streaming {
                let mut response_headers = HeaderMap::new();
                response_headers.insert(
                    "content-type",
                    HeaderValue::from_static("text/event-stream"),
                );
                response_headers.insert("cache-control", HeaderValue::from_static("no-cache"));
                response_headers.insert("connection", HeaderValue::from_static("keep-alive"));
                copy_cascade_headers(&mut response_headers, &hdrs);
                let stream = stream_openai_to_anthropic(
                    body.into_data_stream(),
                    requested_model,
                    message_id,
                    estimated_input_tokens,
                );
                let mut resp = Response::new(Body::from_stream(stream));
                *resp.status_mut() = StatusCode::OK;
                *resp.headers_mut() = response_headers;
                resp
            } else {
                let bytes = match body.collect().await {
                    Ok(b) => b.to_bytes(),
                    Err(_) => {
                        return anthropic_error(
                            StatusCode::BAD_GATEWAY,
                            "api_error",
                            "failed to read backend response",
                        )
                    }
                };
                let openai: Value = match serde_json::from_slice(&bytes) {
                    Ok(v) => v,
                    Err(_) => {
                        return anthropic_error(
                            StatusCode::BAD_GATEWAY,
                            "api_error",
                            "Invalid JSON response from upstream",
                        )
                    }
                };
                let value = to_anthropic_response(&openai, &requested_model, &message_id);
                let mut resp = json_body(value, StatusCode::OK);
                copy_cascade_headers(resp.headers_mut(), &hdrs);
                resp
            }
        }
        Err(e) => {
            let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_GATEWAY);
            if let Some(code) = &e.code {
                return anthropic_error(status, code, &e.context);
            }
            anthropic_error(
                status,
                anthropic_error_type_for_status(status),
                &format!("{}: {}", e.backend, e.context),
            )
        }
    }
}

/// POST /v1/messages/count_tokens — approximate token counting.
///
/// The gateway does not run the model tokenizer, so this returns a documented
/// estimate (~4 characters per token) over the full translated prompt
/// (including `system`, `tools`, `tool_calls`, and image estimates).
pub async fn count_tokens(State(_state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    let (areq, _headers) = match parse_request(req).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let openai_req = to_openai_request(&areq);
    let tokens = estimate_input_tokens(&openai_req);
    json_body(json!({ "input_tokens": tokens }), StatusCode::OK)
}

// ============================================================================
// Outbound Anthropic provider translation (Gateway -> Anthropic upstream)
// ============================================================================

fn openai_part_to_anthropic(part: &MessageContentPart) -> Option<Value> {
    match part {
        MessageContentPart::Text { text } => Some(json!({"type": "text", "text": text})),
        MessageContentPart::ImageUrl { image_url } => {
            let url = image_url.url.as_str();
            if let Some(rest) = url.strip_prefix("data:") {
                if let Some((meta, data)) = rest.split_once(";base64,") {
                    return Some(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": meta,
                            "data": data
                        }
                    }));
                }
            }
            Some(json!({
                "type": "image",
                "source": { "type": "url", "url": url }
            }))
        }
        MessageContentPart::File { file } => {
            if let Some(data_url) = file.get("file_data").and_then(|v| v.as_str()) {
                if let Some(rest) = data_url.strip_prefix("data:") {
                    if let Some((meta, data)) = rest.split_once(";base64,") {
                        return Some(json!({
                            "type": "document",
                            "source": { "type": "base64", "media_type": meta, "data": data }
                        }));
                    }
                }
            }
            if let Some(url) = file.get("url").and_then(|v| v.as_str()) {
                return Some(json!({
                    "type": "document",
                    "source": { "type": "url", "url": url }
                }));
            }
            None
        }
        MessageContentPart::InputAudio { .. } | MessageContentPart::Other(_) => None,
    }
}

/// Translates an internal OpenAI [`ChatCompletionRequest`] into an Anthropic
/// Messages API JSON payload for upstream nodes with `provider = "anthropic"`.
pub fn openai_to_anthropic_request(
    payload: &ChatCompletionRequest,
    top_p: Option<f32>,
    top_k: Option<u32>,
) -> Value {
    let mut system_parts: Vec<String> = Vec::new();
    let mut messages: Vec<Value> = Vec::new();

    for m in &payload.messages {
        if m.role == "system" {
            match &m.content {
                Some(MessageContent::Text(t)) if !t.is_empty() => system_parts.push(t.clone()),
                Some(MessageContent::Parts(parts)) => {
                    for p in parts {
                        if let MessageContentPart::Text { text } = p {
                            if !text.is_empty() {
                                system_parts.push(text.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
            continue;
        }

        if m.role == "tool" {
            let tool_use_id = m.tool_call_id.as_deref().unwrap_or("toolu_cascade");
            let content = match &m.content {
                Some(MessageContent::Text(t)) => t.clone(),
                Some(MessageContent::Parts(parts)) => parts
                    .iter()
                    .filter_map(|p| match p {
                        MessageContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                None => String::new(),
            };
            let block = json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content
            });
            // Merge consecutive `tool` messages into one Anthropic `user` message.
            if let Some(last) = messages.last_mut() {
                if last.get("role").and_then(|r| r.as_str()) == Some("user") {
                    if let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                        if arr
                            .first()
                            .and_then(|b| b.get("type"))
                            .and_then(|t| t.as_str())
                            == Some("tool_result")
                        {
                            arr.push(block);
                            continue;
                        }
                    }
                }
            }
            messages.push(json!({ "role": "user", "content": [block] }));
            continue;
        }

        let role = if m.role == "assistant" {
            "assistant"
        } else {
            "user"
        };
        let mut blocks: Vec<Value> = Vec::new();
        match &m.content {
            Some(MessageContent::Text(t)) if !t.is_empty() => {
                blocks.push(json!({"type": "text", "text": t}));
            }
            Some(MessageContent::Parts(parts)) => {
                for p in parts {
                    if let Some(b) = openai_part_to_anthropic(p) {
                        blocks.push(b);
                    }
                }
            }
            _ => {}
        }
        if let Some(Value::Array(tool_calls)) = &m.tool_calls {
            for tc in tool_calls {
                let id = tc
                    .get("id")
                    .and_then(|i| i.as_str())
                    .unwrap_or("toolu_cascade");
                let name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .unwrap_or("");
                let args = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                    .unwrap_or("{}");
                let input: Value = serde_json::from_str(args).unwrap_or_else(|_| json!({}));
                blocks.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input
                }));
            }
        }
        if blocks.is_empty() {
            blocks.push(json!({"type": "text", "text": ""}));
        }
        messages.push(json!({ "role": role, "content": blocks }));
    }

    let mut body = serde_json::Map::new();
    body.insert("model".to_string(), json!(payload.model));
    let max_tokens = payload
        .max_tokens
        .map(u64::from)
        .or_else(|| {
            payload
                .extra
                .get("max_completion_tokens")
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(4096);
    body.insert("max_tokens".to_string(), json!(max_tokens));
    body.insert("messages".to_string(), Value::Array(messages));
    if !system_parts.is_empty() {
        body.insert("system".to_string(), json!(system_parts.join("\n\n")));
    }
    if let Some(stream) = payload.stream {
        body.insert("stream".to_string(), json!(stream));
    }
    if let Some(temp) = payload.temperature {
        body.insert("temperature".to_string(), json!(temp));
    }
    let effective_top_p = top_p.or_else(|| {
        payload
            .extra
            .get("top_p")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
    });
    if let Some(tp) = effective_top_p {
        body.insert("top_p".to_string(), json!(tp));
    }
    if let Some(tk) = top_k {
        body.insert("top_k".to_string(), json!(tk));
    }
    if let Some(stop) = &payload.stop {
        let seqs = match stop {
            Value::String(s) => Some(vec![Value::String(s.clone())]),
            Value::Array(a) if !a.is_empty() => Some(a.clone()),
            _ => None,
        };
        if let Some(s) = seqs {
            body.insert("stop_sequences".to_string(), Value::Array(s));
        }
    }
    if let Some(Value::Array(tools)) = &payload.tools {
        let converted: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let func = t.get("function")?;
                let name = func.get("name")?.as_str()?;
                let desc = func
                    .get("description")
                    .and_then(|d| d.as_str())
                    .unwrap_or("");
                let schema = func
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                Some(json!({
                    "name": name,
                    "description": desc,
                    "input_schema": schema
                }))
            })
            .collect();
        if !converted.is_empty() {
            body.insert("tools".to_string(), Value::Array(converted));
        }
    }
    if let Some(tc) = &payload.tool_choice {
        let mapped = match tc {
            Value::String(s) if s == "auto" => Some(json!({"type": "auto"})),
            Value::String(s) if s == "required" => Some(json!({"type": "any"})),
            Value::String(s) if s == "none" => Some(json!({"type": "none"})),
            Value::Object(obj) => obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|name| json!({"type": "tool", "name": name})),
            _ => None,
        };
        if let Some(m) = mapped {
            body.insert("tool_choice".to_string(), m);
        }
    }
    Value::Object(body)
}

fn map_anthropic_stop_reason(reason: Option<&str>) -> &'static str {
    match reason {
        Some("max_tokens") => "length",
        Some("tool_use") => "tool_calls",
        _ => "stop",
    }
}

/// Translates a non-streaming Anthropic Messages response back into OpenAI
/// `chat.completion` format.
pub fn anthropic_to_openai_response(anthropic: &Value, model_name: &str) -> Value {
    let id = anthropic
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("chatcmpl-anthropic");
    let mut texts: Vec<&str> = Vec::new();
    let mut thinking: Vec<&str> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();

    if let Some(blocks) = anthropic.get("content").and_then(|c| c.as_array()) {
        for b in blocks {
            match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                        texts.push(t);
                    }
                }
                Some("thinking") => {
                    if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                        thinking.push(t);
                    }
                }
                Some("tool_use") => {
                    let tid = b.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_1");
                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                    let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                    tool_calls.push(json!({
                        "id": tid,
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    }));
                }
                _ => {}
            }
        }
    }

    let mut msg = serde_json::Map::new();
    msg.insert("role".to_string(), json!("assistant"));
    msg.insert("content".to_string(), json!(texts.join("")));
    if !thinking.is_empty() {
        msg.insert("reasoning_content".to_string(), json!(thinking.join("")));
    }
    if !tool_calls.is_empty() {
        msg.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }

    let finish = map_anthropic_stop_reason(anthropic.get("stop_reason").and_then(|s| s.as_str()));
    let input_tokens = anthropic
        .get("usage")
        .and_then(|u| u.get("input_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = anthropic
        .get("usage")
        .and_then(|u| u.get("output_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    json!({
        "id": id,
        "object": "chat.completion",
        "created": chrono::Utc::now().timestamp(),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": finish
        }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens
        }
    })
}

struct OutboundAnthropicSse<S> {
    inner: Pin<Box<S>>,
    buffer: Vec<u8>,
    model: String,
    id: String,
    tool_index_by_block: HashMap<i64, i64>,
    next_tool_index: i64,
    input_tokens: u64,
    done: bool,
    pending: VecDeque<Bytes>,
}

impl<S> OutboundAnthropicSse<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    fn new(inner: S, model: String) -> Self {
        Self {
            inner: Box::pin(inner),
            buffer: Vec::new(),
            model,
            id: new_message_id(),
            tool_index_by_block: HashMap::new(),
            next_tool_index: 0,
            input_tokens: 0,
            done: false,
            pending: VecDeque::new(),
        }
    }

    fn emit_chunk(&mut self, value: Value) {
        let s = serde_json::to_string(&value).unwrap_or_default();
        self.pending
            .push_back(Bytes::from(format!("data: {}\n\n", s)));
    }

    fn process(&mut self, chunk: &[u8]) {
        self.buffer.extend_from_slice(chunk);
        while let Some(frame) = pop_sse_frame(&mut self.buffer) {
            self.handle_frame(&frame);
        }
    }

    fn handle_frame(&mut self, frame: &str) {
        let data_lines: Vec<&str> = frame
            .lines()
            .filter_map(|l| l.strip_prefix("data:").map(str::trim))
            .filter(|d| !d.is_empty())
            .collect();
        if data_lines.is_empty() {
            return;
        }
        let joined = data_lines.join("\n");
        let Ok(ev) = serde_json::from_str::<Value>(&joined) else {
            return;
        };
        match ev.get("type").and_then(|t| t.as_str()) {
            Some("message_start") => {
                if let Some(id) = ev.pointer("/message/id").and_then(|v| v.as_str()) {
                    self.id = id.to_string();
                }
                if let Some(inp) = ev
                    .pointer("/message/usage/input_tokens")
                    .and_then(|v| v.as_u64())
                {
                    self.input_tokens = inp;
                }
                self.emit_chunk(json!({
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": "" },
                        "finish_reason": Value::Null
                    }]
                }));
            }
            Some("content_block_start") => {
                let block_idx = ev.get("index").and_then(|v| v.as_i64()).unwrap_or(0);
                if let Some(cb) = ev.get("content_block") {
                    if cb.get("type").and_then(|t| t.as_str()) == Some("tool_use") {
                        let tool_idx = self.next_tool_index;
                        self.next_tool_index += 1;
                        self.tool_index_by_block.insert(block_idx, tool_idx);
                        let tid = cb.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_1");
                        let name = cb.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        self.emit_chunk(json!({
                            "id": self.id,
                            "object": "chat.completion.chunk",
                            "model": self.model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [{
                                        "index": tool_idx,
                                        "id": tid,
                                        "type": "function",
                                        "function": { "name": name, "arguments": "" }
                                    }]
                                },
                                "finish_reason": Value::Null
                            }]
                        }));
                    }
                }
            }
            Some("content_block_delta") => {
                let block_idx = ev.get("index").and_then(|v| v.as_i64()).unwrap_or(0);
                if let Some(delta) = ev.get("delta") {
                    match delta.get("type").and_then(|t| t.as_str()) {
                        Some("text_delta") => {
                            if let Some(text) = delta.get("text").and_then(|t| t.as_str()) {
                                self.emit_chunk(json!({
                                    "id": self.id,
                                    "object": "chat.completion.chunk",
                                    "model": self.model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "content": text },
                                        "finish_reason": Value::Null
                                    }]
                                }));
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(t) = delta.get("thinking").and_then(|t| t.as_str()) {
                                self.emit_chunk(json!({
                                    "id": self.id,
                                    "object": "chat.completion.chunk",
                                    "model": self.model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "reasoning_content": t },
                                        "finish_reason": Value::Null
                                    }]
                                }));
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(partial) =
                                delta.get("partial_json").and_then(|t| t.as_str())
                            {
                                let tool_idx = self
                                    .tool_index_by_block
                                    .get(&block_idx)
                                    .copied()
                                    .unwrap_or(0);
                                self.emit_chunk(json!({
                                    "id": self.id,
                                    "object": "chat.completion.chunk",
                                    "model": self.model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": tool_idx,
                                                "function": { "arguments": partial }
                                            }]
                                        },
                                        "finish_reason": Value::Null
                                    }]
                                }));
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some("message_delta") => {
                let stop_reason = ev.pointer("/delta/stop_reason").and_then(|s| s.as_str());
                let finish = map_anthropic_stop_reason(stop_reason);
                let out_tokens = ev
                    .pointer("/usage/output_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let inp_tokens = ev
                    .pointer("/usage/input_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(self.input_tokens);
                self.emit_chunk(json!({
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish
                    }],
                    "usage": {
                        "prompt_tokens": inp_tokens,
                        "completion_tokens": out_tokens,
                        "total_tokens": inp_tokens + out_tokens
                    }
                }));
            }
            Some("message_stop") => {
                self.finish();
            }
            _ => {}
        }
    }

    fn finish(&mut self) {
        if self.done {
            return;
        }
        if !self.buffer.is_empty() {
            let leftover = String::from_utf8_lossy(&self.buffer).to_string();
            self.buffer.clear();
            self.handle_frame(&leftover);
        }
        self.pending
            .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
        self.done = true;
    }
}

/// Converts an upstream Anthropic Messages SSE stream into OpenAI SSE bytes
/// so downstream `emit_complete_sse_events` / `ChatUsageTracker` / clients
/// consume uniform OpenAI frames.
pub fn stream_anthropic_to_openai<S>(
    inner: S,
    model: String,
) -> impl Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let state = OutboundAnthropicSse::new(inner, model);
    stream::unfold(state, |mut st| async move {
        loop {
            if let Some(out) = st.pending.pop_front() {
                return Some((Ok(out), st));
            }
            if st.done {
                return None;
            }
            match st.inner.next().await {
                Some(Ok(chunk)) => st.process(&chunk),
                Some(Err(e)) => {
                    st.done = true;
                    return Some((Err(std::io::Error::other(e)), st));
                }
                None => st.finish(),
            }
        }
    })
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(value: Value) -> AnthropicMessagesRequest {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn maps_system_and_plain_messages() {
        let req = parse(json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 100,
            "system": "You are helpful.",
            "messages": [
                {"role": "user", "content": "Hi"}
            ]
        }));
        let openai = to_openai_request(&req);
        assert_eq!(openai.model, "claude-3-5-sonnet");
        assert_eq!(openai.max_tokens, Some(100));
        assert_eq!(openai.messages.len(), 2);
        assert_eq!(openai.messages[0].role, "system");
        assert_eq!(openai.messages[1].role, "user");
    }

    #[test]
    fn maps_tools_and_tool_choice() {
        let req = parse(json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": {"type": "tool", "name": "get_weather"}
        }));
        let openai = to_openai_request(&req);
        let tools = openai.tools.unwrap();
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert_eq!(
            openai.tool_choice.unwrap()["function"]["name"],
            "get_weather"
        );
    }

    #[test]
    fn splits_tool_results_into_tool_messages() {
        let req = parse(json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}
                ]}
            ]
        }));
        let openai = to_openai_request(&req);
        assert_eq!(openai.messages[0].role, "assistant");
        assert!(openai.messages[0].tool_calls.is_some());
        assert_eq!(openai.messages[1].role, "tool");
        assert_eq!(openai.messages[1].tool_call_id.as_deref(), Some("toolu_1"));
    }

    #[test]
    fn maps_response_with_tool_use() {
        let openai = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Checking",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4}
        });
        let out = to_anthropic_response(&openai, "claude-3-5-sonnet", "msg_1");
        assert_eq!(out["type"], "message");
        assert_eq!(out["stop_reason"], "tool_use");
        assert_eq!(out["content"][0]["type"], "text");
        assert_eq!(out["content"][1]["type"], "tool_use");
        assert_eq!(out["content"][1]["input"]["city"], "Paris");
        assert_eq!(out["usage"]["input_tokens"], 12);
    }

    #[test]
    fn maps_length_finish_to_max_tokens() {
        let openai = json!({
            "choices": [{"message": {"content": "x"}, "finish_reason": "length"}],
            "usage": {}
        });
        let out = to_anthropic_response(&openai, "m", "msg_2");
        assert_eq!(out["stop_reason"], "max_tokens");
    }

    async fn run_stream(chunks: Vec<&str>) -> String {
        let items: Vec<Result<Bytes, axum::Error>> = chunks
            .iter()
            .map(|c| Ok(Bytes::from(c.to_string())))
            .collect();
        let inner = stream::iter(items);
        let out = stream_openai_to_anthropic(inner, "m".to_string(), "msg_3".to_string(), 42);
        futures_util::pin_mut!(out);
        let mut collected = String::new();
        while let Some(item) = out.next().await {
            collected.push_str(&String::from_utf8_lossy(&item.unwrap()));
        }
        collected
    }

    #[tokio::test]
    async fn streams_text_events() {
        let out = run_stream(vec![
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        ])
        .await;
        assert!(out.contains("event: message_start"));
        assert!(out.contains("\"type\":\"content_block_start\""));
        assert!(out.contains("\"type\":\"text_delta\""));
        assert!(out.contains("\"text\":\"Hello\""));
        assert!(out.contains("\"text\":\" world\""));
        assert!(out.contains("event: message_delta"));
        assert!(out.contains("\"stop_reason\":\"end_turn\""));
        assert!(out.contains("event: message_stop"));
        assert_eq!(out.matches("\"type\":\"content_block_start\"").count(), 1);
    }

    #[tokio::test]
    async fn streams_tool_use_events() {
        let out = run_stream(vec![
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Paris\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        ]).await;
        assert!(out.contains("\"type\":\"tool_use\""));
        assert!(out.contains("\"type\":\"input_json_delta\""));
        assert!(out.contains("\"stop_reason\":\"tool_use\""));
        assert!(out.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn handles_frames_split_across_chunks() {
        let out = run_stream(vec![
            "data: {\"choices\":[{\"delta\":{\"content\":\"He",
            "llo\"}}]}\n\ndata: [DONE]\n\n",
        ])
        .await;
        assert!(out.contains("\"text\":\"Hello\""));
        assert!(out.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn parallel_interleaved_tool_calls_stay_open_until_finish() {
        let out = run_stream(vec![
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c0\",\"function\":{\"name\":\"a\",\"arguments\":\"\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c1\",\"function\":{\"name\":\"b\",\"arguments\":\"\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"x\\\":1}\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"{\\\"y\\\":2}\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":77,\"completion_tokens\":12}}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        ])
        .await;
        // Both tool blocks must start before either stops, and delta for index 0
        // must appear before content_block_stop for index 0.
        let stop0 = out
            .find("\"index\":0,\"type\":\"content_block_stop\"")
            .or_else(|| out.find("\"type\":\"content_block_stop\",\"index\":0"))
            .unwrap_or_else(|| panic!("missing stop for index 0 in {out}"));
        let delta0 = out.find("\"partial_json\":\"{\\\"x\\\":1}\"").unwrap();
        assert!(
            delta0 < stop0,
            "delta for index 0 emitted after stop: {out}"
        );
        let stop1 = out
            .find("\"index\":1,\"type\":\"content_block_stop\"")
            .or_else(|| out.find("\"type\":\"content_block_stop\",\"index\":1"))
            .unwrap_or_else(|| panic!("missing stop for index 1 in {out}"));
        let delta1 = out.find("\"partial_json\":\"{\\\"y\\\":2}\"").unwrap();
        assert!(
            delta1 < stop1,
            "delta for index 1 emitted after stop: {out}"
        );
        assert!(
            out.contains("\"input_tokens\":77"),
            "real input_tokens emitted: {out}"
        );
        assert!(
            out.contains("\"output_tokens\":12"),
            "output_tokens emitted: {out}"
        );
    }

    #[tokio::test]
    async fn handles_crlf_and_multiline_data_frames() {
        let out = run_stream(vec![
            "data: {\"choices\":[{\"delta\":\r\ndata: {\"content\":\"CRLF\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n",
        ])
        .await;
        assert!(out.contains("\"text\":\"CRLF\""), "{out}");
        assert!(
            out.contains("\"input_tokens\":42"),
            "seeded input_tokens: {out}"
        );
        assert!(out.contains("event: message_stop"));
    }

    #[test]
    fn translates_top_p_top_k_is_error_document_and_tool_result_images() {
        let req = parse(json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 100,
            "top_p": 0.9,
            "top_k": 40,
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "internal"},
                    {"type": "tool_use", "id": "toolu_1", "name": "snap", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": [
                        {"type": "text", "text": "boom"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                    ]},
                    {"type": "document", "title": "notes", "source": {"type": "text", "data": "hello doc"}}
                ]}
            ]
        }));
        let openai = to_openai_request(&req);
        let sampling = openai
            .metadata
            .as_ref()
            .unwrap()
            .get("_cascade_sampling")
            .unwrap();
        assert!((sampling["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(sampling["top_k"], 40);
        // tool message carries [TOOL ERROR], user message carries extracted image + document text
        assert_eq!(openai.messages[1].role, "tool");
        match openai.messages[1].content.as_ref().unwrap() {
            MessageContent::Text(t) => assert!(t.starts_with("[TOOL ERROR] boom"), "{t}"),
            other => panic!("expected text, got {other:?}"),
        }
        assert_eq!(openai.messages[2].role, "user");
        match openai.messages[2].content.as_ref().unwrap() {
            MessageContent::Parts(parts) => {
                assert!(parts
                    .iter()
                    .any(|p| matches!(p, MessageContentPart::ImageUrl { .. })));
                assert!(parts.iter().any(
                    |p| matches!(p, MessageContentPart::Text { text } if text.contains("hello doc"))
                ));
            }
            other => panic!("expected parts, got {other:?}"),
        }
    }

    #[test]
    fn estimate_input_tokens_counts_system_tools_and_images() {
        let small = parse(json!({
            "model": "claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hi"}]
        }));
        let big = parse(json!({
            "model": "claude-3-5-sonnet",
            "system": "S".repeat(400),
            "tools": [{"name": "search", "description": "D".repeat(400), "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Hi"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
            ]}]
        }));
        let t_small = estimate_input_tokens(&to_openai_request(&small));
        let t_big = estimate_input_tokens(&to_openai_request(&big));
        assert!(t_big > t_small + 1100, "small={t_small}, big={t_big}");
    }

    #[test]
    fn outbound_anthropic_request_and_response_round_trip() {
        let req = parse(json!({
            "model": "claude-3-5-sonnet",
            "max_tokens": 512,
            "top_p": 0.85,
            "top_k": 20,
            "system": "Be concise.",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"name": "calc", "description": "math", "input_schema": {"type": "object"}}]
        }));
        let openai = to_openai_request(&req);
        let out_req = openai_to_anthropic_request(&openai, Some(0.85), Some(20));
        assert_eq!(out_req["system"], "Be concise.");
        assert!((out_req["top_p"].as_f64().unwrap() - 0.85).abs() < 1e-5);
        assert_eq!(out_req["top_k"], 20);
        assert_eq!(out_req["tools"][0]["name"], "calc");
        assert!(out_req.get("stream_options").is_none());

        let ant_resp = json!({
            "id": "msg_ant_1",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "step 1"},
                {"type": "text", "text": "42"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 15, "output_tokens": 6}
        });
        let oai_resp = anthropic_to_openai_response(&ant_resp, "cascade-hybrid-v1");
        assert_eq!(oai_resp["model"], "cascade-hybrid-v1");
        assert_eq!(oai_resp["choices"][0]["message"]["content"], "42");
        assert_eq!(
            oai_resp["choices"][0]["message"]["reasoning_content"],
            "step 1"
        );
        assert_eq!(oai_resp["usage"]["prompt_tokens"], 15);
        assert_eq!(oai_resp["usage"]["completion_tokens"], 6);
    }
}
