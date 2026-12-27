#![forbid(unsafe_code)]

//! Built-in zero-dependency LSP 3.17 server (`kresc lsp`) speaking JSON-RPC 2.0 over stdio.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use crate::checker;
use crate::fmt::format_kres;
use crate::manifest;
use crate::modules;
use crate::parser::{parse_program, BUILTIN_VERBS};
use crate::ast::{FnDef, Program, StructDef, EnumDef};

// ============================================================================
// Minimal Zero-Dependency JSON Value, Parser & Serializer
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }

    fn as_usize(&self) -> Option<usize> {
        if let Self::Number(n) = self {
            if *n >= 0.0 && n.is_finite() {
                return Some(*n as usize);
            }
        }
        None
    }

    fn get(&self, key: &str) -> Option<&Json> {
        if let Self::Object(map) = self {
            map.get(key)
        } else {
            None
        }
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Json::as_str)
    }

    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => {
                if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                    out.push_str(&(*n as i64).to_string());
                } else {
                    out.push_str(&n.to_string());
                }
            }
            Self::Str(s) => {
                out.push('"');
                out.push_str(&manifest::json_escape(s));
                out.push('"');
            }
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&manifest::json_escape(k));
                    out.push_str("\":");
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.expect_lit(b"null", Json::Null),
            Some(b't') => self.expect_lit(b"true", Json::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", Json::Bool(false)),
            Some(b'"') => self.parse_string().map(Json::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(format!("unexpected byte `{}` at {}", b as char, self.pos)),
            None => Err("unexpected EOF in JSON".into()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\u escape".into());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid utf8 in \\u escape".to_string())?;
        let code = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex escape `\\u{s}`"))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // skip opening quote
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.bytes.get(self.pos).copied().ok_or("trailing backslash")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            if self.bytes[self.pos..].starts_with(b"\\u") {
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    let cp = 0x10000
                                        + (((u32::from(hi) - 0xD800) << 10)
                                            | (u32::from(lo) - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                }
                            }
                        } else if let Some(ch) = char::from_u32(u32::from(hi)) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid escape `\\{}`", other as char)),
                }
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid utf8 in JSON string".to_string())?;
                let ch = rest.chars().next().ok_or("unexpected EOF in string")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(format!("expected `,` or `]` at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected string key at {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected `:` at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Object(map));
                }
                _ => return Err(format!("expected `,` or `}}` at {}", self.pos)),
            }
        }
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf8 in number".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number `{s}`"))?;
        Ok(Json::Number(n))
    }
}

fn parse_json(src: &str) -> Result<Json, String> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing garbage at {}", p.pos));
    }
    Ok(val)
}

fn json_obj(entries: Vec<(&str, Json)>) -> Json {
    let mut map = BTreeMap::new();
    for (k, v) in entries {
        map.insert(k.to_string(), v);
    }
    Json::Object(map)
}

fn json_rpc_response(id: Json, result: Json) -> String {
    json_obj(vec![
        ("jsonrpc", Json::Str("2.0".into())),
        ("id", id),
        ("result", result),
    ])
    .to_json_string()
}

fn json_rpc_error(id: Json, code: i64, message: &str) -> String {
    json_obj(vec![
        ("jsonrpc", Json::Str("2.0".into())),
        ("id", id),
        (
            "error",
            json_obj(vec![
                ("code", Json::Number(code as f64)),
                ("message", Json::Str(message.to_string())),
            ]),
        ),
    ])
    .to_json_string()
}

fn json_rpc_notification(method: &str, params: Json) -> String {
    json_obj(vec![
        ("jsonrpc", Json::Str("2.0".into())),
        ("method", Json::Str(method.to_string())),
        ("params", params),
    ])
    .to_json_string()
}

// ============================================================================
// Content-Length Framing
// ============================================================================

/// Reads a single `Content-Length`-framed JSON-RPC message from `reader`.
pub fn read_message<R: BufRead>(reader: &mut R) -> io::Result<Option<String>> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Content-Length") {
                content_length = v.trim().parse::<usize>().ok();
            }
        }
    }
    let len = content_length.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing Content-Length header")
    })?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Writes a single `Content-Length`-framed JSON-RPC message to `writer`.
pub fn write_message<W: Write>(writer: &mut W, payload: &str) -> io::Result<()> {
    write!(
        writer,
        "Content-Length: {}\r\n\r\n{}",
        payload.len(),
        payload
    )?;
    writer.flush()
}

// ============================================================================
// Language Server Core
// ============================================================================

/// Built-in zero-dependency LSP server for Kres source files.
#[derive(Debug, Default)]
pub struct LspServer {
    documents: BTreeMap<String, String>,
    shutdown_requested: bool,
    should_exit: bool,
}

impl LspServer {
    /// Creates a new empty [`LspServer`] instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` after the client sends the `exit` notification.
    #[must_use]
    pub fn should_exit(&self) -> bool {
        self.should_exit
    }

    /// Runs the JSON-RPC 2.0 loop over standard input and standard output.
    pub fn run_stdio() -> io::Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = io::BufReader::new(stdin.lock());
        let mut writer = io::BufWriter::new(stdout.lock());
        let mut server = Self::new();

        while let Some(raw) = read_message(&mut reader)? {
            for reply in server.handle_message(&raw) {
                write_message(&mut writer, &reply)?;
            }
            if server.should_exit() {
                break;
            }
        }
        Ok(())
    }

    /// Handles a single JSON-RPC 2.0 message string and returns any outgoing
    /// JSON-RPC responses or notifications (unframed).
    pub fn handle_message(&mut self, msg: &str) -> Vec<String> {
        let parsed = match parse_json(msg) {
            Ok(v) => v,
            Err(e) => {
                return vec![json_rpc_error(Json::Null, -32700, &format!("parse error: {e}"))];
            }
        };

        let id = parsed.get("id").cloned();
        let Some(method) = parsed.get_str("method") else {
            return Vec::new();
        };
        let params = parsed.get("params");

        match method {
            "initialize" => {
                let caps = json_obj(vec![
                    ("textDocumentSync", Json::Number(1.0)),
                    ("hoverProvider", Json::Bool(true)),
                    ("definitionProvider", Json::Bool(true)),
                    ("documentFormattingProvider", Json::Bool(true)),
                ]);
                let result = json_obj(vec![
                    ("capabilities", caps),
                    (
                        "serverInfo",
                        json_obj(vec![
                            ("name", Json::Str("kresc-lsp".into())),
                            ("version", Json::Str(env!("CARGO_PKG_VERSION").into())),
                        ]),
                    ),
                ]);
                id.map(|i| vec![json_rpc_response(i, result)])
                    .unwrap_or_default()
            }
            "initialized" => Vec::new(),
            "shutdown" => {
                self.shutdown_requested = true;
                id.map(|i| vec![json_rpc_response(i, Json::Null)])
                    .unwrap_or_default()
            }
            "exit" => {
                self.should_exit = true;
                Vec::new()
            }
            "textDocument/didOpen" => {
                if let Some(td) = params.and_then(|p| p.get("textDocument")) {
                    if let (Some(uri), Some(text)) = (td.get_str("uri"), td.get_str("text")) {
                        self.documents.insert(uri.to_string(), text.to_string());
                        return vec![publish_diagnostics(uri, text)];
                    }
                }
                Vec::new()
            }
            "textDocument/didChange" => {
                if let Some(p) = params {
                    let uri = p.get("textDocument").and_then(|td| td.get_str("uri"));
                    let text = p
                        .get("contentChanges")
                        .and_then(|c| {
                            if let Json::Array(arr) = c {
                                arr.last().and_then(|item| item.get_str("text"))
                            } else {
                                None
                            }
                        });
                    if let (Some(uri), Some(text)) = (uri, text) {
                        self.documents.insert(uri.to_string(), text.to_string());
                        return vec![publish_diagnostics(uri, text)];
                    }
                }
                Vec::new()
            }
            "textDocument/didSave" => {
                if let Some(p) = params {
                    if let Some(uri) = p.get("textDocument").and_then(|td| td.get_str("uri")) {
                        if let Some(text) = p.get_str("text") {
                            self.documents.insert(uri.to_string(), text.to_string());
                        }
                        if let Some(doc) = self.documents.get(uri) {
                            return vec![publish_diagnostics(uri, doc)];
                        }
                    }
                }
                Vec::new()
            }
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|td| td.get_str("uri"))
                {
                    self.documents.remove(uri);
                    return vec![json_rpc_notification(
                        "textDocument/publishDiagnostics",
                        json_obj(vec![
                            ("uri", Json::Str(uri.to_string())),
                            ("diagnostics", Json::Array(Vec::new())),
                        ]),
                    )];
                }
                Vec::new()
            }
            "textDocument/hover" => {
                let result = self.handle_hover(params).unwrap_or(Json::Null);
                id.map(|i| vec![json_rpc_response(i, result)])
                    .unwrap_or_default()
            }
            "textDocument/definition" => {
                let result = self.handle_definition(params).unwrap_or(Json::Null);
                id.map(|i| vec![json_rpc_response(i, result)])
                    .unwrap_or_default()
            }
            "textDocument/formatting" => {
                let result = self
                    .handle_formatting(params)
                    .unwrap_or_else(|| Json::Array(Vec::new()));
                id.map(|i| vec![json_rpc_response(i, result)])
                    .unwrap_or_default()
            }
            other => id
                .map(|i| {
                    vec![json_rpc_error(
                        i,
                        -32601,
                        &format!("method not found: {other}"),
                    )]
                })
                .unwrap_or_default(),
        }
    }

    fn doc_and_pos<'a>(&'a self, params: Option<&'a Json>) -> Option<(&'a str, &'a str, usize, usize)> {
        let p = params?;
        let uri = p.get("textDocument")?.get_str("uri")?;
        let pos = p.get("position")?;
        let line = pos.get("line")?.as_usize()?;
        let col = pos.get("character")?.as_usize()?;
        let doc = self.documents.get(uri)?.as_str();
        Some((uri, doc, line, col))
    }

    fn handle_hover(&self, params: Option<&Json>) -> Option<Json> {
        let (_uri, doc, line, col) = self.doc_and_pos(params)?;
        let word = word_at(doc, line, col)?;
        let markdown = hover_for_symbol(doc, &word)?;
        Some(json_obj(vec![(
            "contents",
            json_obj(vec![
                ("kind", Json::Str("markdown".into())),
                ("value", Json::Str(markdown)),
            ]),
        )]))
    }

    fn handle_definition(&self, params: Option<&Json>) -> Option<Json> {
        let (uri, doc, line, col) = self.doc_and_pos(params)?;
        let word = word_at(doc, line, col)?;
        let prog = parse_program(doc).ok()?;
        let def_line_1based = find_definition_line(&prog, &word)?;
        let def_line = def_line_1based.saturating_sub(1);
        let start_char = doc
            .lines()
            .nth(def_line)
            .and_then(|l| l.find(&word))
            .unwrap_or(0);
        let end_char = start_char + word.len();

        Some(json_obj(vec![
            ("uri", Json::Str(uri.to_string())),
            (
                "range",
                json_obj(vec![
                    (
                        "start",
                        json_obj(vec![
                            ("line", Json::Number(def_line as f64)),
                            ("character", Json::Number(start_char as f64)),
                        ]),
                    ),
                    (
                        "end",
                        json_obj(vec![
                            ("line", Json::Number(def_line as f64)),
                            ("character", Json::Number(end_char as f64)),
                        ]),
                    ),
                ]),
            ),
        ]))
    }

    fn handle_formatting(&self, params: Option<&Json>) -> Option<Json> {
        let uri = params?.get("textDocument")?.get_str("uri")?;
        let doc = self.documents.get(uri)?;
        let formatted = format_kres(doc);
        if formatted == *doc {
            return Some(Json::Array(Vec::new()));
        }
        let (end_line, end_char) = end_position(doc);
        let edit = json_obj(vec![
            (
                "range",
                json_obj(vec![
                    (
                        "start",
                        json_obj(vec![
                            ("line", Json::Number(0.0)),
                            ("character", Json::Number(0.0)),
                        ]),
                    ),
                    (
                        "end",
                        json_obj(vec![
                            ("line", Json::Number(end_line as f64)),
                            ("character", Json::Number(end_char as f64)),
                        ]),
                    ),
                ]),
            ),
            ("newText", Json::Str(formatted)),
        ]);
        Some(Json::Array(vec![edit]))
    }
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let decoded = percent_decode(rest);
    Some(PathBuf::from(decoded))
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn publish_diagnostics(uri: &str, src: &str) -> String {
    let check_res = if let Some(path) = uri_to_path(uri) {
        modules::parse_source_with_base(src, path.parent())
            .and_then(|prog| checker::check_and_lower(&prog))
    } else {
        crate::compile_to_ir(src)
    };

    let diagnostics = match check_res {
        Ok(_) => Vec::new(),
        Err(err) => {
            let d = manifest::error_details(&err);
            let line0 = d.line.saturating_sub(1);
            let end_col = src
                .lines()
                .nth(line0)
                .map(|l| l.len().max(1))
                .unwrap_or(1);
            let message = if d.suggested_fix.is_empty() {
                d.message
            } else {
                format!("{}\nFix: {}", d.message, d.suggested_fix)
            };
            let code = format!("{}:{}", d.invariant, d.kind);
            vec![json_obj(vec![
                (
                    "range",
                    json_obj(vec![
                        (
                            "start",
                            json_obj(vec![
                                ("line", Json::Number(line0 as f64)),
                                ("character", Json::Number(0.0)),
                            ]),
                        ),
                        (
                            "end",
                            json_obj(vec![
                                ("line", Json::Number(line0 as f64)),
                                ("character", Json::Number(end_col as f64)),
                            ]),
                        ),
                    ]),
                ),
                ("severity", Json::Number(1.0)),
                ("code", Json::Str(code)),
                ("source", Json::Str("kresc".into())),
                ("message", Json::Str(message)),
            ])]
        }
    };

    json_rpc_notification(
        "textDocument/publishDiagnostics",
        json_obj(vec![
            ("uri", Json::Str(uri.to_string())),
            ("diagnostics", Json::Array(diagnostics)),
        ]),
    )
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn word_at(doc: &str, line: usize, col: usize) -> Option<String> {
    let text = doc.lines().nth(line)?;
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut idx = col.min(bytes.len().saturating_sub(1));
    if !is_ident_byte(bytes[idx]) && col > 0 && is_ident_byte(bytes[col - 1]) {
        idx = col - 1;
    }
    if !is_ident_byte(bytes[idx]) {
        return None;
    }
    let mut start = idx;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = idx + 1;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    Some(text[start..end].to_string())
}

fn end_position(doc: &str) -> (usize, usize) {
    if doc.is_empty() {
        return (0, 0);
    }
    let mut line = 0usize;
    let mut col = 0usize;
    for ch in doc.chars() {
        if ch == '\n' {
            line += 1;
            col = 0;
        } else {
            col += 1;
        }
    }
    (line, col)
}

fn find_definition_line(prog: &Program, name: &str) -> Option<usize> {
    if let Some(f) = prog.fns.iter().find(|f| f.name == name) {
        return Some(f.line);
    }
    if let Some(s) = prog.structs.iter().find(|s| s.name == name) {
        return Some(s.line);
    }
    if let Some(e) = prog.enums.iter().find(|e| e.name == name) {
        return Some(e.line);
    }
    None
}

fn format_fn_signature(f: &FnDef, ring: u8) -> String {
    let mut sig = format!("def-fn {}", f.name);
    if let Some(r) = f.ring {
        sig.push_str(&format!(" ring {r}"));
    }
    if let Some((n, _)) = &f.params.in_param {
        sig.push_str(&format!(" of {n}"));
    }
    if let Some((n, _)) = &f.params.in2_param {
        sig.push_str(&format!(" against {n}"));
    }
    if let Some((n, _)) = &f.params.mut_param {
        sig.push_str(&format!(" !{n}"));
    }
    if let Some((n, _)) = &f.params.out_param {
        sig.push_str(&format!(" to {n}"));
    }
    if let Some((n, ty, _)) = &f.params.via_cap {
        sig.push_str(&format!(" via {n} : {ty:?}"));
    }
    for (n, ty, _) in &f.params.extra_via_caps {
        sig.push_str(&format!(" via {n} : {ty:?}"));
    }
    if let Some((n, ty, _)) = &f.params.arena_cap {
        sig.push_str(&format!(" in {n} : {ty:?}"));
    }
    if let Some((n, _)) = &f.params.fuel_cap {
        sig.push_str(&format!(" {n} : Fuel"));
    }
    let ring_label = match ring {
        0 => "ring 0 (pure compute)",
        1 => "ring 1 (arena/memory)",
        2 => "ring 2 (local I/O & clock)",
        _ => "ring 3 (net/epoll/ffi)",
    };
    format!("```kres\n{sig}\n```\nInferred privilege: **{ring_label}**")
}

fn format_struct_hover(s: &StructDef) -> String {
    let mut out = format!("```kres\nstruct {} {{\n", s.name);
    for f in &s.fields {
        out.push_str(&format!(
            "    {} : {:?}  // offset {}\n",
            f.name, f.ty, f.offset
        ));
    }
    out.push_str("}\n```\n");
    out.push_str(&format!(
        "Size: **{} bytes**, alignment: **{} bytes**",
        s.size, s.align
    ));
    out
}

fn format_enum_hover(e: &EnumDef) -> String {
    let mut out = format!("```kres\nenum {} {{\n", e.name);
    for v in &e.variants {
        out.push_str(&format!("    {} = {}\n", v.name, v.tag));
    }
    out.push_str("}\n```\n");
    out.push_str(&format!("Variants: **{}**", e.variants.len()));
    out
}

fn builtin_verb_doc(verb: &str) -> Option<&'static str> {
    match verb {
        "set-val" => Some("`set-val of <expr> to <dst>` — binds a `U64` value or copies into `<dst>`."),
        "add-val" => Some("`add-val !<dst> of <rhs>` — adds `<rhs>` into mutable `!<dst>`."),
        "sub-val" => Some("`sub-val !<dst> of <rhs>` — subtracts `<rhs>` from mutable `!<dst>`."),
        "mul-val" => Some("`mul-val !<dst> of <rhs>` — multiplies mutable `!<dst>` by `<rhs>`."),
        "div-val" => Some("`div-val !<dst> of <rhs>` — divides mutable `!<dst>` by `<rhs>`."),
        "diff" => Some("`diff from <a> against <b> to <dst>` — computes `|a - b|` or difference."),
        "set-fuel" => Some("`set-fuel !<fuel> of <n>` — initializes bounded loop/execution fuel counter."),
        "fuel-left" => Some("`fuel-left of <fuel> to <dst>` — reads remaining fuel ticks."),
        "looping" => Some("`looping <fuel> of <max> { ... }` — bounded terminating loop consuming `<fuel>`."),
        "out-write" => Some("`out-write of \"...\" via <stdout>` — writes literal bytes to stdout (ring 2)."),
        "out-num" => Some("`out-num of <expr> via <stdout>` — writes decimal `U64` to stdout (ring 2)."),
        "out-f64" => Some("`out-f64 of <expr> via <stdout>` — writes `F64` value to stdout (ring 2)."),
        "out-log" => Some("`out-log of <expr> via <logger>` — emits structured log entry (ring 2)."),
        "seal-exit" => Some("`seal-exit of <code> via <proc>` — terminates process via `exit_group` (ring 2)."),
        "alloc-slab" => Some("`alloc-slab in <arena> of <bytes> to <ptr>` — bump-allocates arena slab (ring 1)."),
        "try-alloc-slab" => Some("`try-alloc-slab in <arena> of <bytes> to <opt>` — fallible arena allocation returning `OptRaw` (ring 1)."),
        "alloc-struct" => Some("`alloc-struct in <arena> of <Struct> to <ptr>` — allocates aligned struct in arena (ring 1)."),
        "get-field" => Some("`get-field of <ptr>.<field> in <arena> to <dst>` — loads typed struct field (ring 1)."),
        "set-field" => Some("`set-field !<ptr>.<field> of <val> in <arena>` — stores typed struct field (ring 1)."),
        "wipe-arena" => Some("`wipe-arena in <arena>` — resets arena bump cursor to zero (ring 1)."),
        "swap-arena" => Some("`swap-arena !<arena>` — flips `PingPongArena` from `Idle` to `StandbyFlushing` (ring 1)."),
        "wipe-standby" => Some("`wipe-standby !<arena>` — completes standby flush back to `Idle` (ring 1)."),
        "boot-wal" => Some("`<fuel> boot-wal of <key> via <storage> to <wal>` — opens encrypted CRC/SHA-256 WAL."),
        "add-append" => Some("`<fuel> add-append !<wal> of <payload> via <storage> to <seq>` — appends record to WAL."),
        "seal-commit" => Some("`<fuel> seal-commit !<wal> via <storage> to <seq>` — commits WAL epoch durably."),
        "seal-close" => Some("`seal-close !<wal>` — linearly consumes and closes an open WAL handle."),
        "wipe-secret" => Some("`wipe-secret !<key>` — zeroes and consumes a linear `Key16` secret."),
        "wipe-live" => Some("`wipe-live !<res>` — linearly consumes a live resource handle."),
        "open-read" => Some("`open-read of <path> via <fs> to <fd>` — opens file read-only (ring 2)."),
        "open-create" => Some("`open-create of <path> via <fs> to <fd>` — creates/truncates file (ring 2)."),
        "close-fd" => Some("`close-fd !<fd> via <fs>` — linearly closes file descriptor (ring 2)."),
        "clock-ns" => Some("`clock-ns via <clock> to <ns>` — reads monotonic clock nanoseconds (ring 2)."),
        "sock-tcp" => Some("`sock-tcp via <net> to <sock>` — creates TCP socket (ring 3)."),
        "close-sock" => Some("`close-sock !<sock> via <net>` — linearly closes socket (ring 3)."),
        "try-ffi-open" => Some("`try-ffi-open of <lib> via <ffi> to <opt_lib>` — opens shared library (ring 3)."),
        "ffi-sym" => Some("`ffi-sym !<lib> of <symbol> via <ffi> to <opt_fn>` — resolves symbol address (ring 3)."),
        "ffi-call" => Some("`ffi-call(of <fn>, ...) via <ffi> to <ret>` — invokes C ABI symbol (ring 3)."),
        "ffi-close" => Some("`ffi-close !<lib> via <ffi>` — linearly closes dynamic library handle (ring 3)."),
        _ if BUILTIN_VERBS.contains(&verb) => Some("Built-in Kres verb."),
        _ => None,
    }
}

fn hover_for_symbol(doc: &str, word: &str) -> Option<String> {
    if let Ok(prog) = parse_program(doc) {
        if let Some((idx, f)) = prog.fns.iter().enumerate().find(|(_, f)| f.name == word) {
            let rings = checker::infer_fn_rings(&prog);
            let ring = rings.get(idx).copied().unwrap_or_else(|| f.ring.unwrap_or(0));
            return Some(format_fn_signature(f, ring));
        }
        if let Some(s) = prog.structs.iter().find(|s| s.name == word) {
            return Some(format_struct_hover(s));
        }
        if let Some(e) = prog.enums.iter().find(|e| e.name == word) {
            return Some(format_enum_hover(e));
        }
    }
    builtin_verb_doc(word).map(|desc| format!("**`{word}`** (built-in verb)\n\n{desc}"))
}
