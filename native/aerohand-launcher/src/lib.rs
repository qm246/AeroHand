//! Zero-dependency native utilities powering AeroHand's Rust launcher and fast CLI helper:
//! - Loopback HTTP/1.1 client with local `X-AeroHand-Token` authentication (`127.0.0.1:<port>`)
//! - Millisecond-fast read-only header scanner for chunked passive idle recordings (`data/passive_*`)

use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_API_PORT: u16 = 17420;
const HEADER_SCAN_BYTES: usize = 2048;

#[derive(Debug, Clone, PartialEq)]
pub struct PassiveScanSummary {
    pub dir: String,
    pub chunks: usize,
    pub hand_present_idle_hours: f64,
    pub total_mb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HttpResponse {
    pub status: u16,
    pub body: String,
}

pub fn default_token_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("AeroHand")
            .join("api_token"),
    )
}

pub fn read_api_token(path: Option<&Path>) -> Result<String, String> {
    let fp = match path {
        Some(p) => p.to_path_buf(),
        None => default_token_path().ok_or_else(|| "HOME environment variable not set".to_string())?,
    };
    let raw = fs::read_to_string(&fp)
        .map_err(|e| format!("Unable to read API token at {}: {}", fp.display(), e))?;
    let tok = raw.trim().to_string();
    if tok.is_empty() {
        return Err(format!("API token file is empty: {}", fp.display()));
    }
    Ok(tok)
}

/// Extract numeric `"hand_present_idle_hours": <float>` from the leading JSON metadata bytes
/// without parsing the full multi-megabyte `samples` array.
pub fn extract_idle_hours_from_head(head: &str) -> Option<f64> {
    let needle = "\"hand_present_idle_hours\"";
    let idx = head.find(needle)?;
    let rest = &head[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-'))
        .unwrap_or(after.len());
    if end == 0 {
        return None;
    }
    let val: f64 = after[..end].parse().ok()?;
    if val.is_finite() && val >= 0.0 {
        Some(val)
    } else {
        None
    }
}

/// Fast read-only scan of all `aerohand_passive_*.json` chunks inside `dir`.
pub fn scan_passive_dir(dir: &Path) -> PassiveScanSummary {
    let mut chunks: usize = 0;
    let mut idle_hours: f64 = 0.0;
    let mut total_bytes: u64 = 0;

    if let Ok(entries) = fs::read_dir(dir) {
        let mut buf = [0u8; HEADER_SCAN_BYTES];
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.starts_with("aerohand_passive_") || !name.ends_with(".json") {
                continue;
            }
            chunks += 1;
            if let Ok(meta) = entry.metadata() {
                total_bytes += meta.len();
            }
            if let Ok(mut f) = File::open(&path) {
                if let Ok(n) = f.read(&mut buf) {
                    let head = String::from_utf8_lossy(&buf[..n]);
                    if let Some(h) = extract_idle_hours_from_head(&head) {
                        idle_hours += h;
                    }
                }
            }
        }
    }

    PassiveScanSummary {
        dir: dir.display().to_string(),
        chunks,
        hand_present_idle_hours: (idle_hours * 1_000_000.0).round() / 1_000_000.0,
        total_mb: ((total_bytes as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0,
    }
}

/// Validate a safe relative passive directory path under `data/` (blocks traversal & absolute paths).
pub fn is_safe_passive_rel_dir(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.contains('\\') {
        return false;
    }
    let parts: Vec<&str> = trimmed.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 || parts[0] != "data" {
        return false;
    }
    parts.iter().all(|p| {
        *p != "."
            && *p != ".."
            && p.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    })
}

/// Escape a minimal JSON string value safely without pulling in serde.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Minimal stdlib-only loopback HTTP/1.1 request to AeroHand's local Control API.
pub fn api_request(
    port: u16,
    method: &str,
    path: &str,
    token: &str,
    json_body: Option<&str>,
) -> Result<HttpResponse, String> {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let timeout = Duration::from_secs(3);
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Cannot connect to AeroHand API on 127.0.0.1:{}: {}", port, e))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let body = json_body.unwrap_or("");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-AeroHand-Token: {token}\r\nConnection: close\r\n"
    );
    if method != "GET" {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    req.push_str(body);

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Write error: {}", e))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("Read error: {}", e))?;
    let resp_str = String::from_utf8_lossy(&raw);
    let (head, resp_body) = resp_str
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response from AeroHand API".to_string())?;
    let status_line = head.lines().next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);

    Ok(HttpResponse {
        status,
        body: resp_body.to_string(),
    })
}

pub fn unix_timestamp_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn test_extract_idle_hours_from_head() {
        let head = r#"{"schema":"aerohand_pinch_v2","session_meta":{"chunk_index":1,"hand_present_idle_hours":0.1255,"subject":"minh"}}"#;
        let h = extract_idle_hours_from_head(head).expect("hours parsed");
        assert!((h - 0.1255).abs() < 1e-9);
        assert_eq!(extract_idle_hours_from_head(r#"{"schema":"v2"}"#), None);
        assert_eq!(
            extract_idle_hours_from_head(r#"{"hand_present_idle_hours": -1.5}"#),
            None
        );
    }

    #[test]
    fn test_scan_passive_dir_counts_chunks_and_hours() {
        let tmp = std::env::temp_dir().join(format!(
            "aerohand_rust_scan_test_{}_{}",
            std::process::id(),
            unix_timestamp_s()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        fs::write(
            tmp.join("aerohand_passive_minh_20261130_chunk0001.json"),
            r#"{"schema":"aerohand_pinch_v2","session_meta":{"hand_present_idle_hours":0.42}}"#,
        )
        .unwrap();
        fs::write(
            tmp.join("aerohand_passive_minh_20261130_chunk0002.json"),
            r#"{"schema":"aerohand_pinch_v2","session_meta":{"hand_present_idle_hours":0.58}}"#,
        )
        .unwrap();
        // Unrelated file must be ignored
        fs::write(tmp.join("notes.json"), r#"{"hand_present_idle_hours":99.0}"#).unwrap();

        let summary = scan_passive_dir(&tmp);
        assert_eq!(summary.chunks, 2);
        assert!((summary.hand_present_idle_hours - 1.0).abs() < 1e-6);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_is_safe_passive_rel_dir() {
        assert!(is_safe_passive_rel_dir("data/passive_dev"));
        assert!(is_safe_passive_rel_dir("data/passive_heldout"));
        assert!(!is_safe_passive_rel_dir("/tmp/evil"));
        assert!(!is_safe_passive_rel_dir("data/../etc"));
        assert!(!is_safe_passive_rel_dir("other/passive_dev"));
        assert!(!is_safe_passive_rel_dir(""));
    }

    #[test]
    fn test_api_request_loopback_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let n = sock.read(&mut req_buf).unwrap();
            let req = String::from_utf8_lossy(&req_buf[..n]).to_string();
            assert!(req.contains("GET /api/passive/status HTTP/1.1"));
            assert!(req.contains("X-AeroHand-Token: test-secret"));
            let body = r#"{"active":true,"total_dir_idle_hours":0.75}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).unwrap();
        });

        let res = api_request(port, "GET", "/api/passive/status", "test-secret", None).unwrap();
        assert_eq!(res.status, 200);
        assert!(res.body.contains("\"active\":true"));
        handle.join().unwrap();
    }
}
