//! DB-free MCP (Model Context Protocol) gateway client: JSON-RPC 2.0 over HTTP
//! (plain POST / Streamable HTTP), JSON or SSE replies.

use crate::state::is_blocked_ip;
use reqwest::{header, Client, Url};
use serde_json::{json, Value};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(10);
const MAX_BODY: usize = 2 * 1024 * 1024;
const SESSION_HEADER: &str = "Mcp-Session-Id";

#[derive(Clone)]
pub enum McpAuth {
    None,
    Bearer(String),
    Header { name: String, value: String },
}

// Secrets never appear in Debug output.
impl std::fmt::Debug for McpAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpAuth::None => write!(f, "None"),
            McpAuth::Bearer(_) => write!(f, "Bearer(***)"),
            McpAuth::Header { name, .. } => write!(f, "Header {{ name: {name:?}, value: *** }}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct McpServerSpec {
    pub name: String,
    pub endpoint: Url,
    pub auth: McpAuth,
}

#[derive(Debug, Clone, PartialEq)]
pub struct McpTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// http/https only; literal-IP hosts must not be loopback/private/link-local/metadata
/// unless `allow_private`. Hostnames are not resolved here (DNS-rebinding needs a
/// connect-time resolver; revisit if untrusted users can register servers).
pub fn validate_endpoint(url: &str, allow_private: bool) -> Result<Url, String> {
    let parsed = Url::parse(url).map_err(|e| format!("invalid url: {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!("disallowed url scheme {:?}", parsed.scheme()));
    }
    let host = parsed.host_str().ok_or("missing url host")?;
    let host = host.trim_matches(|c| c == '[' || c == ']');
    if !allow_private {
        if let Ok(ip) = host.parse::<std::net::IpAddr>() {
            if is_blocked_ip(ip) {
                return Err(format!("blocked non-public ip {ip}"));
            }
        }
    }
    Ok(parsed)
}

pub fn namespaced(server: &str, tool: &str) -> String {
    format!("{server}.{tool}")
}

/// Splits at the first '.', so server names must not contain '.'.
pub fn split_namespaced(s: &str) -> Option<(&str, &str)> {
    s.split_once('.')
        .filter(|(a, b)| !a.is_empty() && !b.is_empty())
}

pub fn aggregate_tools(servers: Vec<(String, Vec<McpTool>)>) -> Vec<Value> {
    servers
        .into_iter()
        .flat_map(|(server, tools)| {
            tools.into_iter().map(move |t| {
                json!({
                    "name": namespaced(&server, &t.name),
                    "server": server,
                    "tool": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                })
            })
        })
        .collect()
}

/// POST one JSON-RPC message. Returns (result, session id from response header).
async fn rpc(
    client: &Client,
    spec: &McpServerSpec,
    session: Option<&str>,
    body: Value,
    expect_reply: bool,
) -> Result<(Value, Option<String>), String> {
    let mut req = client
        .post(spec.endpoint.clone())
        .timeout(TIMEOUT)
        .header(header::ACCEPT, "application/json, text/event-stream")
        .json(&body);
    req = match &spec.auth {
        McpAuth::None => req,
        McpAuth::Bearer(t) => req.bearer_auth(t),
        McpAuth::Header { name, value } => req.header(name.as_str(), value.as_str()),
    };
    if let Some(s) = session {
        req = req.header(SESSION_HEADER, s);
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("mcp request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("mcp upstream HTTP {}", resp.status()));
    }
    let sid = resp
        .headers()
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("mcp read failed: {e}"))?
    {
        if buf.len() + chunk.len() > MAX_BODY {
            return Err("mcp response exceeds 2MB cap".into());
        }
        buf.extend_from_slice(&chunk);
    }
    if !expect_reply {
        return Ok((Value::Null, sid));
    }
    let text = String::from_utf8_lossy(&buf);
    let want_id = body.get("id");
    let msg = parse_reply(&text, is_sse, want_id)?;
    if let Some(err) = msg.get("error") {
        return Err(format!("mcp error: {err}"));
    }
    let result = msg
        .get("result")
        .cloned()
        .ok_or("mcp reply missing result")?;
    Ok((result, sid))
}

fn parse_reply(text: &str, is_sse: bool, want_id: Option<&Value>) -> Result<Value, String> {
    if !is_sse {
        if let Ok(v) = serde_json::from_str::<Value>(text.trim()) {
            return Ok(v);
        }
    }
    // SSE (or mislabeled): first `data:` payload whose id matches the request.
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data:") {
            if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                if want_id.is_none() || v.get("id") == want_id {
                    return Ok(v);
                }
            }
        }
    }
    Err("mcp reply is neither JSON nor SSE json".into())
}

/// initialize + notifications/initialized; returns the session id, if any.
async fn handshake(client: &Client, spec: &McpServerSpec) -> Result<Option<String>, String> {
    let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
        "protocolVersion":"2025-03-26","capabilities":{},
        "clientInfo":{"name":"cascade-llm","version":env!("CARGO_PKG_VERSION")}}});
    let (_, sid) = rpc(client, spec, None, init, true).await?;
    let note = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
    rpc(client, spec, sid.as_deref(), note, false).await?;
    Ok(sid)
}

pub async fn list_tools(client: &Client, spec: &McpServerSpec) -> Result<Vec<McpTool>, String> {
    let sid = handshake(client, spec).await?;
    let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}});
    let (result, _) = rpc(client, spec, sid.as_deref(), req, true).await?;
    let tools = result
        .get("tools")
        .and_then(Value::as_array)
        .ok_or("mcp tools/list: missing tools array")?;
    Ok(tools
        .iter()
        .filter_map(|t| {
            Some(McpTool {
                name: t.get("name")?.as_str()?.to_string(),
                description: t
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                input_schema: t
                    .get("inputSchema")
                    .or_else(|| t.get("input_schema"))
                    .cloned()
                    .unwrap_or_else(|| json!({"type":"object"})),
            })
        })
        .collect())
}

pub async fn call_tool(
    client: &Client,
    spec: &McpServerSpec,
    tool: &str,
    args: Value,
) -> Result<Value, String> {
    let sid = handshake(client, spec).await?;
    let req = json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
        "params":{"name":tool,"arguments":args}});
    rpc(client, spec, sid.as_deref(), req, true)
        .await
        .map(|(v, _)| v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        http::{HeaderMap, StatusCode},
        response::{IntoResponse, Response},
        routing::post,
        Json, Router,
    };

    fn reply(headers: &HeaderMap, body: Value, sse: bool) -> Response {
        let id = body["id"].clone();
        if id.is_null() {
            return StatusCode::ACCEPTED.into_response();
        }
        let sid = headers.get(SESSION_HEADER).and_then(|v| v.to_str().ok());
        let method = body["method"].as_str().unwrap_or_default();
        let result =
            match method {
                "initialize" => json!({"protocolVersion":"2025-03-26"}),
                _ if sid != Some("sess-1") => return Json(
                    json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":"no session"}}),
                )
                .into_response(),
                "tools/list" => json!({"tools":[
                {"name":"echo","description":"Echo","inputSchema":{"type":"object"}},
                {"description":"nameless, skipped"}]}),
                "tools/call" => json!({"echo": body["params"]["arguments"]}),
                _ => {
                    return Json(
                        json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"nope"}}),
                    )
                    .into_response()
                }
            };
        let msg = json!({"jsonrpc":"2.0","id":id,"result":result});
        let mut resp = if sse {
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                format!("event: message\ndata: {msg}\n\n"),
            )
                .into_response()
        } else {
            Json(msg).into_response()
        };
        resp.headers_mut()
            .insert(SESSION_HEADER, "sess-1".parse().unwrap());
        resp
    }

    async fn serve() -> String {
        let app = Router::new()
            .route(
                "/json",
                post(|h: HeaderMap, Json(b): Json<Value>| async move { reply(&h, b, false) }),
            )
            .route(
                "/sse",
                post(|h: HeaderMap, Json(b): Json<Value>| async move { reply(&h, b, true) }),
            )
            .route(
                "/auth",
                post(|h: HeaderMap, Json(b): Json<Value>| async move {
                    if h.get("authorization").and_then(|v| v.to_str().ok()) != Some("Bearer tok") {
                        return StatusCode::UNAUTHORIZED.into_response();
                    }
                    reply(&h, b, false)
                }),
            );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        format!("http://{addr}")
    }

    fn spec(base: &str, path: &str, auth: McpAuth) -> McpServerSpec {
        McpServerSpec {
            name: "srv".into(),
            endpoint: validate_endpoint(&format!("{base}{path}"), true).unwrap(),
            auth,
        }
    }

    #[tokio::test]
    async fn list_and_call_json() {
        let base = serve().await;
        let c = Client::new();
        let s = spec(&base, "/json", McpAuth::None);
        let tools = list_tools(&c, &s).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].input_schema, json!({"type":"object"}));
        let out = call_tool(&c, &s, "echo", json!({"x":1})).await.unwrap();
        assert_eq!(out, json!({"echo":{"x":1}}));
    }

    #[tokio::test]
    async fn list_and_call_sse() {
        let base = serve().await;
        let c = Client::new();
        let s = spec(&base, "/sse", McpAuth::None);
        assert_eq!(list_tools(&c, &s).await.unwrap().len(), 1);
        let out = call_tool(&c, &s, "echo", json!("hi")).await.unwrap();
        assert_eq!(out, json!({"echo":"hi"}));
    }

    #[tokio::test]
    async fn bearer_auth_sent_and_required() {
        let base = serve().await;
        let c = Client::new();
        let ok = spec(&base, "/auth", McpAuth::Bearer("tok".into()));
        assert_eq!(list_tools(&c, &ok).await.unwrap().len(), 1);
        let bad = spec(&base, "/auth", McpAuth::None);
        assert!(list_tools(&c, &bad).await.unwrap_err().contains("401"));
    }

    #[test]
    fn ssrf_rejected() {
        for u in [
            "http://127.0.0.1/",
            "http://10.0.0.5/mcp",
            "http://169.254.169.254/latest",
            "http://[::1]/",
            "ftp://example.com/",
            "file:///etc/passwd",
        ] {
            assert!(validate_endpoint(u, false).is_err(), "{u}");
        }
        assert!(validate_endpoint("http://127.0.0.1/", true).is_ok());
        assert!(validate_endpoint("https://example.com/mcp", false).is_ok());
    }

    #[test]
    fn debug_masks_secrets() {
        let s = McpServerSpec {
            name: "n".into(),
            endpoint: Url::parse("http://example.com").unwrap(),
            auth: McpAuth::Bearer("supersecret".into()),
        };
        assert!(!format!("{s:?}").contains("supersecret"));
        let h = McpAuth::Header {
            name: "X-Key".into(),
            value: "hunter2".into(),
        };
        let d = format!("{h:?}");
        assert!(d.contains("X-Key") && !d.contains("hunter2"));
    }

    #[test]
    fn namespacing_and_aggregate() {
        assert_eq!(namespaced("a", "b"), "a.b");
        assert_eq!(split_namespaced("a.b.c"), Some(("a", "b.c")));
        assert_eq!(split_namespaced("nodot"), None);
        assert_eq!(split_namespaced(".x"), None);
        let t = McpTool {
            name: "t".into(),
            description: "d".into(),
            input_schema: json!({}),
        };
        let agg = aggregate_tools(vec![("s".into(), vec![t])]);
        assert_eq!(agg[0]["name"], "s.t");
        assert_eq!(agg[0]["server"], "s");
        assert_eq!(agg[0]["tool"], "t");
    }
}
