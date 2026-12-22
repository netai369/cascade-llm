//! Streamable HTTP MCP server (`/mcp`) backed by the shared `GatewayState`.

use std::sync::Arc;

use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, Request},
};
use http_body_util::BodyExt;
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
    transport::streamable_http_server::{
        session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
    },
    ServerHandler,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{handlers, state::GatewayState};

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct RouteChatRequest {
    #[schemars(description = "Prompt or task to send to the target model")]
    pub prompt: String,
    #[schemars(
        description = "Optional model ID or routing alias (e.g. 'fast', 'reasoning', 'ornith-9b')"
    )]
    pub model: Option<String>,
    #[schemars(description = "Optional system instruction prepended as a system message")]
    pub system: Option<String>,
    #[schemars(description = "Optional sampling temperature")]
    pub temperature: Option<f64>,
    #[schemars(description = "Optional maximum number of completion tokens")]
    pub max_tokens: Option<u32>,
}

#[derive(Clone)]
pub struct CascadeMcpServer {
    state: Arc<GatewayState>,
    tool_router: ToolRouter<Self>,
}

impl CascadeMcpServer {
    pub fn new(state: Arc<GatewayState>) -> Self {
        Self {
            state,
            tool_router: Self::tool_router(),
        }
    }
}

#[tool_router]
impl CascadeMcpServer {
    #[tool(
        description = "Route a prompt through the Cascade LLM gateway to the matching local or cloud model."
    )]
    async fn route_chat(&self, Parameters(req): Parameters<RouteChatRequest>) -> CallToolResult {
        let model = req
            .model
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| self.state.config.cascade_model_name.clone());

        let mut messages = Vec::with_capacity(2);
        if let Some(sys) = req.system.filter(|s| !s.trim().is_empty()) {
            messages.push(json!({ "role": "system", "content": sys }));
        }
        messages.push(json!({ "role": "user", "content": req.prompt }));

        let mut body = json!({
            "model": model,
            "messages": messages,
            "stream": false,
        });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(mt) = req.max_tokens {
            body["max_tokens"] = json!(mt);
        }

        let http_req = match Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-request-origin", "mcp")
            .body(Body::from(body.to_string()))
        {
            Ok(r) => r,
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "failed to build chat request: {e}"
                ))]);
            }
        };

        let resp = handlers::chat_completions(State(self.state.clone()), http_req).await;
        let status = resp.status();
        let bytes = match resp.into_body().collect().await {
            Ok(b) => b.to_bytes(),
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "failed to read upstream response: {e}"
                ))]);
            }
        };

        if !status.is_success() {
            let text = String::from_utf8_lossy(&bytes);
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "cascade error (HTTP {status}): {text}"
            ))]);
        }

        let reply = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| {
                v.pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());

        CallToolResult::success(vec![ContentBlock::text(reply)])
    }

    #[tool(description = "List models currently discovered and available on the Cascade gateway.")]
    async fn list_models(&self) -> CallToolResult {
        let resp = handlers::list_models(State(self.state.clone()), HeaderMap::new()).await;
        response_to_tool_result(resp).await
    }

    #[tool(description = "Return the Cascade gateway health report.")]
    async fn health(&self) -> CallToolResult {
        let resp = handlers::health_check(State(self.state.clone()), HeaderMap::new()).await;
        response_to_tool_result(resp).await
    }
}

async fn response_to_tool_result(resp: axum::response::Response) -> CallToolResult {
    let status = resp.status();
    let bytes = match resp.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(e) => {
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "failed to read response body: {e}"
            ))]);
        }
    };
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if status.is_success() {
        CallToolResult::success(vec![ContentBlock::text(text)])
    } else {
        CallToolResult::error(vec![ContentBlock::text(format!("HTTP {status}: {text}"))])
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for CascadeMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(
                "cascade-llm-mcp",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions("Cascade LLM gateway MCP endpoint for multi-provider model routing.")
    }
}

/// Builds the Tower service for `/mcp` backed by `LocalSessionManager`.
pub fn service(
    state: Arc<GatewayState>,
) -> StreamableHttpService<CascadeMcpServer, LocalSessionManager> {
    StreamableHttpService::new(
        move || Ok(CascadeMcpServer::new(state.clone())),
        LocalSessionManager::default().into(),
        StreamableHttpServerConfig::default(),
    )
}
