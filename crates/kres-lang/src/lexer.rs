#![forbid(unsafe_code)]

use crate::ast::CompileError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Bang,
    At,
    Colon,
    Comma,
    Dot,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    EqEq,
    FatArrow,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    Newline,
    Int(u64),
    Float(u64), // IEEE-754 f64 bit pattern (`to_bits()`)
    Str(Vec<u8>),
    Ident(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, CompileError> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => i += 1,
            b'\n' => {
                out.push(Token { kind: TokenKind::Newline, line });
                line += 1;
                i += 1;
            }
            b';' => {
                out.push(Token { kind: TokenKind::Newline, line });
                i += 1;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Token { kind: TokenKind::NotEq, line });
                i += 2;
            }
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Token { kind: TokenKind::EqEq, line });
                i += 2;
            }
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                out.push(Token { kind: TokenKind::FatArrow, line });
                i += 2;
            }
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'<' => {
                out.push(Token { kind: TokenKind::Shl, line });
                i += 2;
            }
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Token { kind: TokenKind::Le, line });
                i += 2;
            }
            b'>' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                out.push(Token { kind: TokenKind::Shr, line });
                i += 2;
            }
            b'>' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Token { kind: TokenKind::Ge, line });
                i += 2;
            }
            b'!' => {
                out.push(Token { kind: TokenKind::Bang, line });
                i += 1;
            }
            b'@' => {
                out.push(Token { kind: TokenKind::At, line });
                i += 1;
            }
            b':' => {
                out.push(Token { kind: TokenKind::Colon, line });
                i += 1;
            }
            b',' => {
                out.push(Token { kind: TokenKind::Comma, line });
                i += 1;
            }
            b'.' => {
                out.push(Token { kind: TokenKind::Dot, line });
                i += 1;
            }
            b'(' => {
                out.push(Token { kind: TokenKind::LParen, line });
                i += 1;
            }
            b')' => {
                out.push(Token { kind: TokenKind::RParen, line });
                i += 1;
            }
            b'{' => {
                out.push(Token { kind: TokenKind::LBrace, line });
                i += 1;
            }
            b'}' => {
                out.push(Token { kind: TokenKind::RBrace, line });
                i += 1;
            }
            b'+' => {
                out.push(Token { kind: TokenKind::Plus, line });
                i += 1;
            }
            b'-' => {
                out.push(Token { kind: TokenKind::Minus, line });
                i += 1;
            }
            b'*' => {
                out.push(Token { kind: TokenKind::Star, line });
                i += 1;
            }
            b'/' => {
                out.push(Token { kind: TokenKind::Slash, line });
                i += 1;
            }
            b'%' => {
                out.push(Token { kind: TokenKind::Percent, line });
                i += 1;
            }
            b'&' => {
                out.push(Token { kind: TokenKind::Amp, line });
                i += 1;
            }
            b'|' => {
                out.push(Token { kind: TokenKind::Pipe, line });
                i += 1;
            }
            b'^' => {
                out.push(Token { kind: TokenKind::Caret, line });
                i += 1;
            }
            b'<' => {
                out.push(Token { kind: TokenKind::Lt, line });
                i += 1;
            }
            b'>' => {
                out.push(Token { kind: TokenKind::Gt, line });
                i += 1;
            }
            b'"' => {
                i += 1;
                let mut buf = Vec::new();
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\n' {
                        return Err(CompileError::Lex {
                            line,
                            msg: "unterminated string literal".into(),
                        });
                    }
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        let esc = match bytes[i] {
                            b'n' => b'\n',
                            b't' => b'\t',
                            b'r' => b'\r',
                            b'\\' => b'\\',
                            b'"' => b'"',
                            other => {
                                return Err(CompileError::Lex {
                                    line,
                                    msg: format!("unknown escape \\{}", other as char),
                                });
                            }
                        };
                        buf.push(esc);
                    } else {
                        buf.push(bytes[i]);
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(CompileError::Lex {
                        line,
                        msg: "unterminated string literal".into(),
                    });
                }
                i += 1;
                out.push(Token { kind: TokenKind::Str(buf), line });
            }
            b'0'..=b'9' => {
                let start = i;
                let is_radix = bytes[i] == b'0'
                    && i + 1 < bytes.len()
                    && matches!(bytes[i + 1], b'b' | b'o' | b'x');
                if is_radix {
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                } else {
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    // Leave unit suffixes `K`/`k`/`M`/`m` (e.g. `arena 64M`, `arena 256K`) as a
                    // separate identifier token while still rejecting malformed suffixes like `12abc`.
                    let is_unit_suffix = i < bytes.len()
                        && matches!(bytes[i], b'K' | b'k' | b'M' | b'm')
                        && (i + 1 >= bytes.len()
                            || !(bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_'));
                    if !is_unit_suffix {
                        while i < bytes.len()
                            && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                        {
                            i += 1;
                        }
                    }
                }
                let raw = std::str::from_utf8(&bytes[start..i])
                    .expect("ascii digits")
                    .replace('_', "");
                if !is_radix
                    && i + 1 < bytes.len()
                    && bytes[i] == b'.'
                    && bytes[i + 1].is_ascii_digit()
                {
                    // Decimal float literal: `digits '.' digits`
                    // Only consumed when `.` is immediately followed by an ASCII digit
                    // so `ptr.field` and `Enum.Variant` stay 100% unambiguous.
                    i += 1; // skip '.'
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let fraw = std::str::from_utf8(&bytes[start..i])
                        .expect("ascii float")
                        .replace('_', "");
                    let val: f64 = fraw.parse().map_err(|_| CompileError::Lex {
                        line,
                        msg: format!("invalid float literal `{fraw}`"),
                    })?;
                    if !val.is_finite() {
                        return Err(CompileError::Lex {
                            line,
                            msg: format!("non-finite float literal `{fraw}`"),
                        });
                    }
                    out.push(Token {
                        kind: TokenKind::Float(val.to_bits()),
                        line,
                    });
                } else {
                    let val = if let Some(bin) = raw.strip_prefix("0b") {
                        u64::from_str_radix(bin, 2)
                    } else if let Some(oct) = raw.strip_prefix("0o") {
                        u64::from_str_radix(oct, 8)
                    } else if let Some(hex) = raw.strip_prefix("0x") {
                        u64::from_str_radix(hex, 16)
                    } else {
                        raw.parse::<u64>()
                    }
                    .map_err(|_| CompileError::Lex {
                        line,
                        msg: format!("invalid integer literal `{raw}`"),
                    })?;
                    out.push(Token { kind: TokenKind::Int(val), line });
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        i += 1;
                    } else if c == b'-'
                        && i + 1 < bytes.len()
                        && bytes[i + 1].is_ascii_alphabetic()
                    {
                        // Allow kebab-case identifiers (`scratch-buf`, `load-u8`, `def-fn`)
                        // while keeping `a-1` and `a - b` unambiguous as subtraction.
                        i += 1;
                    } else {
                        break;
                    }
                }
                let ident = std::str::from_utf8(&bytes[start..i])
                    .expect("ascii ident")
                    .to_string();
                out.push(Token { kind: TokenKind::Ident(ident), line });
            }
            other => {
                return Err(CompileError::Lex {
                    line,
                    msg: format!("unexpected character `{}`", other as char),
                });
            }
        }
    }

    Ok(out)
}
