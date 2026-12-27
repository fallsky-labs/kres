#![forbid(unsafe_code)]

/// Canonically formats Kres source code with 4-space indentation,
/// normalized inline whitespace, preserved `//` comments, and a trailing newline.
#[must_use]
pub fn format_kres(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 16);
    let mut indent: usize = 0;
    let mut prev_blank = true;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }

        let (code_part, comment_part) = split_code_and_comment(trimmed);
        let code_trimmed = code_part.trim();

        // Dedent when a line starts with `}`.
        if code_trimmed.starts_with('}') && indent > 0 {
            indent -= 1;
        }

        for _ in 0..indent {
            out.push_str("    ");
        }

        if !code_trimmed.is_empty() {
            let norm = normalize_code_spacing(code_trimmed);
            out.push_str(&norm);
            if let Some(comment) = comment_part {
                out.push_str("  ");
                out.push_str(comment);
            }
        } else if let Some(comment) = comment_part {
            out.push_str(comment);
        }

        out.push('\n');
        prev_blank = false;

        // Track brace delta strictly on code outside strings and comments.
        let (opens, closes) = count_braces_outside_strings(code_trimmed);
        let leading_close = usize::from(code_trimmed.starts_with('}'));
        let remaining_closes = closes.saturating_sub(leading_close);
        indent = indent.saturating_add(opens).saturating_sub(remaining_closes);
    }

    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn split_code_and_comment(line: &str) -> (&str, Option<&str>) {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return (&line[..i], Some(line[i..].trim_end()));
        }
        i += 1;
    }
    (line, None)
}

fn count_braces_outside_strings(code: &str) -> (usize, usize) {
    let bytes = code.as_bytes();
    let mut in_str = false;
    let mut esc = false;
    let mut opens = 0usize;
    let mut closes = 0usize;
    for &b in bytes {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'{' {
            opens += 1;
        } else if b == b'}' {
            closes += 1;
        }
    }
    (opens, closes)
}

fn normalize_code_spacing(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut in_str = false;
    let mut esc = false;
    let mut last_space = false;
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            last_space = false;
            i += 1;
            continue;
        }

        if b == b'"' {
            in_str = true;
            out.push('"');
            last_space = false;
            i += 1;
            continue;
        }

        if b == b' ' || b == b'\t' {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
            i += 1;
            continue;
        }

        // Remove redundant space before `,` or `;` or `)`
        if (b == b',' || b == b';' || b == b')') && out.ends_with(' ') {
            out.pop();
        }
        // Remove redundant space after `(`
        if b == b'(' {
            out.push('(');
            last_space = true; // suppresses space immediately after `(`
            i += 1;
            continue;
        }

        // Ensure single space after `,` and `;` when followed by non-space
        if b == b',' || b == b';' {
            out.push(b as char);
            last_space = false;
            if i + 1 < bytes.len() && bytes[i + 1] != b' ' && bytes[i + 1] != b'\t' {
                out.push(' ');
                last_space = true;
            }
            i += 1;
            continue;
        }

        out.push(b as char);
        last_space = false;
        i += 1;
    }

    while out.ends_with(' ') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_indentation_comments_and_is_idempotent() {
        let messy = "cap   stdout :   Stdout\n\n\nenum  Color{\nRed,   // primary\nBlue\n}\nset-val   of  (1 + 2)  to x\n";
        let formatted = format_kres(messy);
        assert!(formatted.contains("    Red,  // primary\n"));
        assert!(formatted.contains("set-val of (1 + 2) to x\n"));
        assert_eq!(formatted, format_kres(&formatted), "formatter must be idempotent");
    }
}
