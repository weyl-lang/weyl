//! MCP JSON-RPC 2.0 server transport built on [`rmcp`] and [`tokio`].
//!
//! This module wraps the official `rmcp` Rust SDK so that `weyl-mcp` owns the
//! protocol lifecycle, JSON-RPC 2.0 framing, capability negotiation, and stdio /
//! async-RW transport, while callers (such as `weylc::mcp::McpSession` or
//! isolated unit-test mocks) only implement [`McpBackend`].

use std::borrow::Cow;
use std::sync::Arc;

pub use rmcp;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    JsonObject, ListToolsResult, PaginatedRequestParams, ProtocolVersion, ServerCapabilities,
    ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer, ServiceExt};
use rmcp::{ErrorData as McpError, ServerHandler};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::Mutex;

/// Error returned when starting or running the `rmcp` server fails.
#[derive(Debug)]
pub struct ServerError(pub String);

impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ServerError {}

/// Backend boundary implemented by the host (e.g. `weylc::mcp::McpSession` or a
/// mock handler in isolated tests) without coupling `weyl-mcp` to compiler passes
/// or Lean.
pub trait McpBackend: Send + 'static {
    /// Server metadata, capabilities, and instructions advertised on `initialize`.
    fn server_config(&self) -> ServerConfig;

    /// Tool definitions advertised on `tools/list`.
    fn list_tools(&self) -> Vec<Tool>;

    /// Execute one tool invocation. `Err(message)` is surfaced as an MCP tool error
    /// (`isError: true`) rather than a JSON-RPC protocol error.
    fn call_tool(&mut self, name: &str, arguments: &Value) -> Result<Value, String>;
}

/// Build a [`ServerConfig`] with tools enabled and the given server identity.
pub fn server_config(
    name: impl Into<String>,
    version: impl Into<String>,
    instructions: Option<String>,
) -> ServerConfig {
    let mut cfg = ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        .with_protocol_version(ProtocolVersion::V_2025_06_18)
        .with_server_info(Implementation::new(name, version));
    if let Some(text) = instructions {
        cfg = cfg.with_instructions(text);
    }
    cfg
}

/// Construct an [`rmcp::model::Tool`] from a JSON Schema [`Value`].
pub fn tool_from_schema(
    name: impl Into<Cow<'static, str>>,
    description: impl Into<Cow<'static, str>>,
    input_schema: Value,
) -> Tool {
    let schema_obj: JsonObject = match input_schema {
        Value::Object(map) => map,
        _ => JsonObject::new(),
    };
    Tool::new_with_raw(name, Some(description.into()), Arc::new(schema_obj))
}

/// [`rmcp::ServerHandler`] adapter wrapping any [`McpBackend`].
#[derive(Clone)]
pub struct WeylServer<B: McpBackend> {
    backend: Arc<Mutex<B>>,
    config: ServerConfig,
    tools: Vec<Tool>,
}

impl<B: McpBackend> WeylServer<B> {
    pub fn new(backend: B) -> Self {
        let config = backend.server_config();
        let tools = backend.list_tools();
        Self {
            backend: Arc::new(Mutex::new(backend)),
            config,
            tools,
        }
    }

    /// Access the underlying shared backend handle (useful in tests).
    pub fn backend(&self) -> &Arc<Mutex<B>> {
        &self.backend
    }
}

impl<B: McpBackend> ServerHandler for WeylServer<B> {
    fn get_info(&self) -> ServerConfig {
        self.config.clone()
    }

    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl std::future::Future<Output = Result<ListToolsResult, McpError>> + Send + '_ {
        std::future::ready(Ok(ListToolsResult::with_all_items(self.tools.clone())))
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tools.iter().find(|t| t.name == name).cloned()
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let args = Value::Object(request.arguments.unwrap_or_default());
        let outcome = {
            let mut guard = self.backend.lock().await;
            guard.call_tool(request.name.as_ref(), &args)
        };
        Ok(match outcome {
            Ok(doc) => CallToolResult::structured(doc).into(),
            Err(message) => CallToolResult::error(vec![ContentBlock::text(message)]).into(),
        })
    }
}

/// The JSON-RPC 2.0 reply to a line that is not JSON at all (`-32700`, `id: null`).
pub fn parse_error_reply(detail: &str) -> String {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": null,
        "error": { "code": -32700, "message": format!("Parse error: {detail}") }
    })
    .to_string()
}

/// Serve a [`McpBackend`] over any async `(read, write)` stream pair using `rmcp`'s
/// JSON-RPC 2.0 transport until the peer closes the stream.
///
/// Incoming lines pass through a filter first: a non-blank line that is not JSON is
/// answered with a `-32700` Parse error (as JSON-RPC 2.0 requires) instead of being
/// dropped silently by the transport; every other line goes to `rmcp` unchanged. All
/// output — `rmcp`'s replies and the parse errors — is written whole-line by one task,
/// so lines never interleave.
pub async fn serve_async_rw<B, R, W>(backend: B, read: R, write: W) -> Result<(), ServerError>
where
    B: McpBackend,
    R: AsyncRead + Send + Unpin + 'static,
    W: AsyncWrite + Send + Unpin + 'static,
{
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let (mut to_rmcp, rmcp_read) = tokio::io::duplex(64 * 1024);
    let (rmcp_write, from_rmcp) = tokio::io::duplex(64 * 1024);
    let (lines_tx, mut lines_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    let errors_tx = lines_tx.clone();
    let filter = tokio::spawn(async move {
        let mut input = BufReader::new(read);
        let mut raw = Vec::new();
        loop {
            raw.clear();
            match input.read_until(b'\n', &mut raw).await {
                Ok(0) => return Ok(()),
                Err(e) => return Err(e),
                Ok(_) => {}
            }
            let line = match std::str::from_utf8(&raw) {
                Ok(s) => s,
                Err(e) => {
                    if errors_tx
                        .send(parse_error_reply(&format!("invalid UTF-8: {e}")))
                        .is_err()
                    {
                        return Ok(());
                    }
                    continue;
                }
            };
            let text = line.trim();
            if text.is_empty() {
                continue;
            }
            if let Err(e) = serde_json::from_str::<Value>(text) {
                if errors_tx.send(parse_error_reply(&e.to_string())).is_err() {
                    return Ok(());
                }
                continue;
            }
            if to_rmcp.write_all(line.as_bytes()).await.is_err() {
                return Ok(());
            }
            if to_rmcp.flush().await.is_err() {
                return Ok(());
            }
        }
    });
    let forward = tokio::spawn(async move {
        let mut replies = BufReader::new(from_rmcp);
        let mut line = String::new();
        loop {
            line.clear();
            match replies.read_line(&mut line).await {
                Ok(0) => return Ok(()),
                Err(e) => return Err(e),
                Ok(_) => {
                    if lines_tx.send(line.trim_end().to_string()).is_err() {
                        return Ok(());
                    }
                }
            }
        }
    });
    let mut output = tokio::spawn(async move {
        let mut write = write;
        while let Some(mut line) = lines_rx.recv().await {
            line.push('\n');
            write.write_all(line.as_bytes()).await?;
            write.flush().await?;
        }
        Ok::<(), std::io::Error>(())
    });

    let server = WeylServer::new(backend);
    let serve_fut = async {
        match server.serve((rmcp_read, rmcp_write)).await {
            Ok(running) => running
                .waiting()
                .await
                .map(|_| ())
                .map_err(|e| ServerError(format!("MCP server task failed: {e}"))),
            Err(e) => Err(ServerError(format!("MCP handshake failed: {e}"))),
        }
    };
    tokio::pin!(serve_fut);

    let mut output_done = false;
    let mut output_err: Option<std::io::Error> = None;
    let mut result = tokio::select! {
        res = &mut serve_fut => res,
        out = &mut output => {
            output_done = true;
            match out {
                Ok(Err(e)) => {
                    output_err = Some(e);
                    Err(ServerError(format!(
                        "MCP transport I/O error: {}",
                        output_err.as_ref().expect("just set")
                    )))
                }
                Ok(Ok(())) => serve_fut.await,
                Err(e) => Err(ServerError(format!("MCP output task failed: {e}"))),
            }
        }
    };
    let filter_err = if filter.is_finished() {
        filter.await.ok().and_then(Result::err)
    } else {
        filter.abort();
        None
    };
    let forward_err = if result.is_err() && !forward.is_finished() {
        forward.abort();
        None
    } else {
        forward.await.ok().and_then(Result::err)
    };
    if !output_done {
        output_err = output.await.ok().and_then(Result::err);
    }
    if result.is_ok()
        && let Some(err) = output_err.or(forward_err).or(filter_err)
    {
        result = Err(ServerError(format!("MCP transport I/O error: {err}")));
    }
    result
}

/// Serve a [`McpBackend`] over standard input/output (with the same parse-error
/// filtering as [`serve_async_rw`]).
pub async fn serve_stdio<B: McpBackend>(backend: B) -> Result<(), ServerError> {
    serve_async_rw(backend, tokio::io::stdin(), tokio::io::stdout()).await
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    use super::*;

    struct MockBackend {
        calls: Vec<(String, Value)>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self { calls: Vec::new() }
        }
    }

    impl McpBackend for MockBackend {
        fn server_config(&self) -> ServerConfig {
            server_config(
                "weyl-mock",
                "0.1.0",
                Some("Isolated mock server (no Lean, no compiler passes).".to_string()),
            )
        }

        fn list_tools(&self) -> Vec<Tool> {
            vec![
                tool_from_schema(
                    "echo",
                    "Echo the provided JSON arguments.",
                    json!({
                        "type": "object",
                        "properties": { "msg": { "type": "string" } },
                        "required": ["msg"]
                    }),
                ),
                tool_from_schema(
                    "fail_tool",
                    "Always returns a tool-level error.",
                    json!({ "type": "object", "properties": {} }),
                ),
            ]
        }

        fn call_tool(&mut self, name: &str, arguments: &Value) -> Result<Value, String> {
            self.calls.push((name.to_string(), arguments.clone()));
            match name {
                "echo" => Ok(json!({ "echoed": arguments["msg"], "count": self.calls.len() })),
                "fail_tool" => Err("refused by mock policy".to_string()),
                other => Err(format!("no tool named `{other}`")),
            }
        }
    }

    async fn send_line<W: AsyncWrite + Unpin>(w: &mut W, msg: &Value) {
        let mut s = serde_json::to_string(msg).unwrap();
        s.push('\n');
        w.write_all(s.as_bytes()).await.unwrap();
        w.flush().await.unwrap();
    }

    async fn recv_line<R: AsyncBufReadExt + Unpin>(r: &mut R) -> Value {
        let mut line = String::new();
        let n = r.read_line(&mut line).await.unwrap();
        assert!(n > 0, "unexpected EOF while waiting for JSON-RPC reply");
        serde_json::from_str(&line).unwrap()
    }

    #[tokio::test]
    async fn isolated_rmcp_server_handles_lifecycle_tools_and_errors() {
        let (client_to_server, server_read) = tokio::io::duplex(64 * 1024);
        let (server_write, server_to_client) = tokio::io::duplex(64 * 1024);

        let server_task = tokio::spawn(async move {
            serve_async_rw(MockBackend::new(), server_read, server_write).await
        });

        let mut writer = client_to_server;
        let mut reader = BufReader::new(server_to_client);

        // 1. Initialize handshake
        send_line(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": { "name": "isolated-test", "version": "0.1" }
                }
            }),
        )
        .await;
        let init = recv_line(&mut reader).await;
        assert_eq!(init["jsonrpc"], "2.0");
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(init["result"]["serverInfo"]["name"], "weyl-mock");

        // 2. Notification (no reply)
        send_line(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
        )
        .await;

        // 3. Ping
        send_line(
            &mut writer,
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
        )
        .await;
        let ping = recv_line(&mut reader).await;
        assert_eq!(ping["id"], 2);
        assert!(ping["result"].is_object());

        // 4. tools/list
        send_line(
            &mut writer,
            &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
        )
        .await;
        let list = recv_line(&mut reader).await;
        assert_eq!(list["id"], 3);
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["name"], "echo");
        assert_eq!(tools[1]["name"], "fail_tool");

        // 5. tools/call success (structuredContent + text content)
        send_line(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "echo", "arguments": { "msg": "hello weyl" } }
            }),
        )
        .await;
        let call_ok = recv_line(&mut reader).await;
        assert_eq!(call_ok["id"], 4);
        assert_eq!(call_ok["result"]["isError"], false);
        assert_eq!(
            call_ok["result"]["structuredContent"],
            json!({ "echoed": "hello weyl", "count": 1 })
        );

        // 6. tools/call tool-level error (`isError: true`, not JSON-RPC error)
        send_line(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": { "name": "fail_tool", "arguments": {} }
            }),
        )
        .await;
        let call_err = recv_line(&mut reader).await;
        assert_eq!(call_err["id"], 5);
        assert_eq!(call_err["result"]["isError"], true);
        assert_eq!(
            call_err["result"]["content"][0]["text"],
            "refused by mock policy"
        );

        // 7. Unknown method -> JSON-RPC -32601 Method not found
        send_line(
            &mut writer,
            &json!({ "jsonrpc": "2.0", "id": 6, "method": "no/such" }),
        )
        .await;
        let not_found = recv_line(&mut reader).await;
        assert_eq!(not_found["id"], 6);
        assert_eq!(not_found["error"]["code"], -32601);

        // Close client write end -> server exits cleanly on EOF.
        drop(writer);
        server_task.await.unwrap().unwrap();
    }
}
