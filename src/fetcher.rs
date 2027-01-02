//! SSRF-safe URL fetcher and lightweight HTML-to-text extractor for the
//! link-aware prompt generator.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use serde::{Deserialize, Serialize};
use worker::*;

pub const MAX_SOURCE_URLS: usize = 5;
pub const MAX_URL_LEN: usize = 500;
const MAX_REDIRECTS: usize = 3;
const MAX_RAW_HTML_BYTES: usize = 256 * 1024;
pub const MAX_EXTRACTED_CHARS_PER_URL: usize = 3_500;
const MIN_USEFUL_CHARS: usize = 60;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FetchedSourceStatus {
    Ok,
    ThinContent,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchedSource {
    pub url: String,
    pub status: FetchedSourceStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing)]
    pub text: String,
}

/// Normalize and validate a user-supplied URL, rejecting non-HTTP(S) schemes
/// and loopback/private/link-local/metadata hosts to prevent SSRF.
pub fn validate_source_url(raw: &str) -> std::result::Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("URL cannot be empty.");
    }
    if trimmed.len() > MAX_URL_LEN {
        return Err("URL must be 500 characters or fewer.");
    }

    let candidate = if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("https://{trimmed}")
    };

    let parsed = Url::parse(&candidate).map_err(|_| "Enter a valid http(s) URL.")?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err("Only http:// and https:// URLs are supported.");
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("URLs must not contain embedded credentials.");
    }

    let host = parsed
        .host_str()
        .ok_or("URL must include a hostname.")?
        .trim_end_matches('.')
        .to_ascii_lowercase();

    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host == "metadata.google.internal"
        || !host.contains('.') && host.parse::<IpAddr>().is_err()
    {
        return Err("URL must point to a public website.");
    }

    // Reject IP literals pointing at non-public ranges (IPv4, IPv6, bracketed IPv6).
    let bare_host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = bare_host.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            return Err("URL must point to a public website.");
        }
    }

    Ok(parsed.to_string())
}

/// Validate and deduplicate a list of user-supplied business URLs (0..=5).
pub fn validate_source_urls(raw: &[String]) -> std::result::Result<Vec<String>, &'static str> {
    let mut out = Vec::new();
    for item in raw {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let normalized = validate_source_url(trimmed)?;
        if !out.contains(&normalized) {
            out.push(normalized);
        }
        if out.len() > MAX_SOURCE_URLS {
            return Err("You can add up to 5 links.");
        }
    }
    Ok(out)
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    if ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_unspecified()
        || ip.is_multicast()
    {
        return false;
    }
    // CGNAT 100.64.0.0/10, 0.0.0.0/8, benchmarking 198.18.0.0/15, reserved >= 240.0.0.0
    if (a == 100 && (64..=127).contains(&b))
        || a == 0
        || (a == 198 && (b == 18 || b == 19))
        || a >= 240
    {
        return false;
    }
    true
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_ipv4(v4);
    }
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
        return false;
    }
    let seg0 = ip.segments()[0];
    // Unique local (fc00::/7) and link-local (fe80::/10)
    if (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80 {
        return false;
    }
    true
}

/// Fetch a single validated URL and extract clean text/markdown.
///
/// Uses the native Cloudflare Workers Browser Rendering binding (`env.BROWSER`,
/// `quickAction("markdown", ...)`) when bound so JavaScript-rendered sites are
/// captured cleanly with zero API tokens, falling back to an SSRF-safe direct
/// HTTP fetch + HTML text extractor otherwise.
pub async fn fetch_url_source(env: &Env, url: &str, dev_mode: bool) -> FetchedSource {
    if dev_mode {
        return FetchedSource {
            url: url.to_string(),
            status: FetchedSourceStatus::Ok,
            error: None,
            text: format!(
                "Business website ({url}): Offers products and services with customer support Monday to Saturday, 9am–6pm. Contact us on WhatsApp for pricing, availability, and bookings."
            ),
        };
    }

    let validated_url = match validate_source_url(url) {
        Ok(u) => u,
        Err(msg) => {
            return FetchedSource {
                url: url.to_string(),
                status: FetchedSourceStatus::Failed,
                error: Some(msg.to_string()),
                text: String::new(),
            };
        }
    };

    if let Some(browser_result) = fetch_via_browser_binding(env, &validated_url).await {
        match browser_result {
            Ok(markdown) => {
                let cleaned = collapse_whitespace(&markdown, MAX_EXTRACTED_CHARS_PER_URL);
                if cleaned.chars().count() < MIN_USEFUL_CHARS {
                    return FetchedSource {
                        url: url.to_string(),
                        status: FetchedSourceStatus::ThinContent,
                        error: Some("Page had very little readable text.".to_string()),
                        text: cleaned,
                    };
                }
                return FetchedSource {
                    url: url.to_string(),
                    status: FetchedSourceStatus::Ok,
                    error: None,
                    text: cleaned,
                };
            }
            Err(err) => {
                console_log!(
                    "Cloudflare Browser Rendering binding failed for {}, falling back to direct fetch: {}",
                    validated_url,
                    err
                );
            }
        }
    }

    fetch_direct_html(url, validated_url).await
}

/// Call `env.BROWSER.quickAction("markdown", { url, ... })` on the native
/// `[browser]` binding. Returns `None` if `BROWSER` is not bound.
async fn fetch_via_browser_binding(
    env: &Env,
    target_url: &str,
) -> Option<std::result::Result<String, String>> {
    use wasm_bindgen::{JsCast, JsValue};

    let browser = js_sys::Reflect::get(env.as_ref(), &JsValue::from_str("BROWSER")).ok()?;
    if browser.is_undefined() || browser.is_null() {
        return None;
    }

    let quick_action_val = match js_sys::Reflect::get(&browser, &JsValue::from_str("quickAction")) {
        Ok(v) => v,
        Err(e) => return Some(Err(format!("BROWSER.quickAction lookup failed: {:?}", e))),
    };
    let quick_action: js_sys::Function = match quick_action_val.dyn_into() {
        Ok(f) => f,
        Err(_) => {
            return Some(Err(
                "BROWSER binding does not expose quickAction (requires compatibility_date >= 2026-03-24)".to_string(),
            ))
        }
    };

    let payload = serde_json::json!({
        "url": target_url,
        "rejectResourceTypes": ["image", "media", "font", "stylesheet"],
        "gotoOptions": {
            "waitUntil": "networkidle2",
            "timeout": 15000
        }
    });
    let js_opts = match serde_wasm_bindgen::to_value(&payload) {
        Ok(v) => v,
        Err(e) => return Some(Err(format!("options serialization failed: {e}"))),
    };

    let promise_val = match quick_action.call2(&browser, &JsValue::from_str("markdown"), &js_opts) {
        Ok(v) => v,
        Err(e) => return Some(Err(format!("quickAction call failed: {:?}", e))),
    };
    let res_val =
        match wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(promise_val)).await {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("quickAction promise rejected: {:?}", e))),
        };

    if let Ok(status_val) = js_sys::Reflect::get(&res_val, &JsValue::from_str("status")) {
        if let Some(status) = status_val.as_f64() {
            let code = status as u16;
            if !(200..300).contains(&code) {
                return Some(Err(format!("HTTP {code}")));
            }
        }
    }

    let text_fn_val = match js_sys::Reflect::get(&res_val, &JsValue::from_str("text")) {
        Ok(v) => v,
        Err(e) => return Some(Err(format!("Response.text lookup failed: {:?}", e))),
    };
    let text_fn: js_sys::Function = match text_fn_val.dyn_into() {
        Ok(f) => f,
        Err(_) => return Some(Err("Browser Rendering response missing text()".to_string())),
    };
    let text_promise = match text_fn.call0(&res_val) {
        Ok(p) => p,
        Err(e) => return Some(Err(format!("Response.text() call failed: {:?}", e))),
    };
    let text_val =
        match wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(text_promise)).await {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("Response.text() rejected: {:?}", e))),
        };
    let raw = match text_val.as_string() {
        Some(s) => s,
        None => {
            return Some(Err(
                "Browser Rendering response was not a string".to_string()
            ))
        }
    };

    Some(parse_browser_rendering_markdown(&raw))
}

/// Parse the Cloudflare Browser Rendering `markdown` response: supports both
/// the JSON envelope (`{"success": true, "result": "..."}` / `{"result": "..."}`)
/// and raw markdown text.
pub fn parse_browser_rendering_markdown(raw: &str) -> std::result::Result<String, String> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
        if val.is_object() {
            if val.get("success").and_then(|v| v.as_bool()) == Some(false) {
                let msg = val
                    .get("errors")
                    .and_then(|e| e.get(0))
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .unwrap_or("Browser Rendering returned success=false");
                return Err(msg.to_string());
            }
            if let Some(result) = val.get("result").and_then(|r| r.as_str()) {
                return Ok(result.to_string());
            }
            return Err("Browser Rendering response missing string result".to_string());
        }
    }
    Ok(raw.to_string())
}

async fn fetch_direct_html(original_url: &str, mut current_url: String) -> FetchedSource {
    let url = original_url;

    for hop in 0..=MAX_REDIRECTS {
        let headers = Headers::new();
        let _ = headers.set(
            "User-Agent",
            "ReplybotsPromptBot/1.0 (+https://replybots.app)",
        );
        let _ = headers.set(
            "Accept",
            "text/html, text/plain;q=0.9, application/xhtml+xml;q=0.8",
        );

        let mut init = RequestInit::new();
        init.with_method(Method::Get)
            .with_headers(headers)
            .with_redirect(RequestRedirect::Manual);

        let req = match Request::new_with_init(&current_url, &init) {
            Ok(r) => r,
            Err(e) => {
                return FetchedSource {
                    url: url.to_string(),
                    status: FetchedSourceStatus::Failed,
                    error: Some(format!("Request error: {e}")),
                    text: String::new(),
                };
            }
        };

        let mut resp = match Fetch::Request(req).send().await {
            Ok(r) => r,
            Err(_) => {
                return FetchedSource {
                    url: url.to_string(),
                    status: FetchedSourceStatus::Failed,
                    error: Some("Could not reach this link.".to_string()),
                    text: String::new(),
                };
            }
        };

        let status = resp.status_code();
        if (300..400).contains(&status) {
            if hop == MAX_REDIRECTS {
                return FetchedSource {
                    url: url.to_string(),
                    status: FetchedSourceStatus::Failed,
                    error: Some("Too many redirects.".to_string()),
                    text: String::new(),
                };
            }
            let Some(loc) = resp.headers().get("Location").ok().flatten() else {
                return FetchedSource {
                    url: url.to_string(),
                    status: FetchedSourceStatus::Failed,
                    error: Some("Redirect missing Location header.".to_string()),
                    text: String::new(),
                };
            };
            let next = match Url::parse(&current_url).and_then(|base| base.join(&loc)) {
                Ok(u) => u.to_string(),
                Err(_) => {
                    return FetchedSource {
                        url: url.to_string(),
                        status: FetchedSourceStatus::Failed,
                        error: Some("Invalid redirect URL.".to_string()),
                        text: String::new(),
                    };
                }
            };
            match validate_source_url(&next) {
                Ok(validated) => {
                    current_url = validated;
                    continue;
                }
                Err(msg) => {
                    return FetchedSource {
                        url: url.to_string(),
                        status: FetchedSourceStatus::Failed,
                        error: Some(msg.to_string()),
                        text: String::new(),
                    };
                }
            }
        }

        if !(200..300).contains(&status) {
            return FetchedSource {
                url: url.to_string(),
                status: FetchedSourceStatus::Failed,
                error: Some(format!("Link returned HTTP {status}.")),
                text: String::new(),
            };
        }

        let content_type = resp
            .headers()
            .get("Content-Type")
            .ok()
            .flatten()
            .unwrap_or_default()
            .to_ascii_lowercase();

        let is_plain =
            content_type.contains("text/plain") || content_type.contains("application/json");
        let is_html = content_type.is_empty()
            || content_type.contains("text/html")
            || content_type.contains("application/xhtml+xml");

        if !is_plain && !is_html {
            return FetchedSource {
                url: url.to_string(),
                status: FetchedSourceStatus::Failed,
                error: Some("Link is not a readable web page or text document.".to_string()),
                text: String::new(),
            };
        }

        let raw_text = match resp.text().await {
            Ok(t) => t,
            Err(_) => {
                return FetchedSource {
                    url: url.to_string(),
                    status: FetchedSourceStatus::Failed,
                    error: Some("Failed to read response body.".to_string()),
                    text: String::new(),
                };
            }
        };

        let bounded = truncate_bytes(&raw_text, MAX_RAW_HTML_BYTES);
        let extracted = if is_plain {
            collapse_whitespace(bounded, MAX_EXTRACTED_CHARS_PER_URL)
        } else {
            extract_readable_text(bounded, MAX_EXTRACTED_CHARS_PER_URL)
        };

        if extracted.chars().count() < MIN_USEFUL_CHARS {
            return FetchedSource {
                url: url.to_string(),
                status: FetchedSourceStatus::ThinContent,
                error: Some(
                    "Very little text could be read (site may require JavaScript).".to_string(),
                ),
                text: extracted,
            };
        }

        return FetchedSource {
            url: url.to_string(),
            status: FetchedSourceStatus::Ok,
            error: None,
            text: extracted,
        };
    }

    FetchedSource {
        url: url.to_string(),
        status: FetchedSourceStatus::Failed,
        error: Some("Could not fetch link.".to_string()),
        text: String::new(),
    }
}

fn truncate_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    &s[..idx]
}

/// Strip HTML boilerplate (`script`, `style`, `nav`, `footer`, `svg`, comments),
/// surface `<title>` and meta descriptions, decode common entities, and normalize whitespace.
pub fn extract_readable_text(html: &str, max_chars: usize) -> String {
    let mut header_bits = Vec::new();
    if let Some(title) = extract_tag_inner(html, "title") {
        let clean = decode_entities(&title).trim().to_string();
        if !clean.is_empty() {
            header_bits.push(format!("Title: {clean}"));
        }
    }
    if let Some(desc) = extract_meta_description(html) {
        let clean = decode_entities(&desc).trim().to_string();
        if !clean.is_empty() {
            header_bits.push(format!("Summary: {clean}"));
        }
    }

    let stripped = strip_html_to_text(html);
    let combined = if header_bits.is_empty() {
        stripped
    } else if stripped.is_empty() {
        header_bits.join("\n")
    } else {
        format!("{}\n\n{}", header_bits.join("\n"), stripped)
    };

    collapse_whitespace(&combined, max_chars)
}

fn extract_tag_inner(html: &str, tag: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start_tag = lower.find(&open)?;
    let after_open = lower[start_tag..].find('>')? + start_tag + 1;
    let end_tag = lower[after_open..].find(&close)? + after_open;
    Some(html[after_open..end_tag].to_string())
}

fn extract_meta_description(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let mut cursor = 0;
    while let Some(rel) = lower[cursor..].find("<meta") {
        let start = cursor + rel;
        let Some(end_rel) = lower[start..].find('>') else {
            break;
        };
        let end = start + end_rel + 1;
        let tag_lower = &lower[start..end];
        if tag_lower.contains("name=\"description\"")
            || tag_lower.contains("name='description'")
            || tag_lower.contains("property=\"og:description\"")
            || tag_lower.contains("property='og:description'")
        {
            if let Some(content) = extract_attr(&html[start..end], "content") {
                return Some(content);
            }
        }
        cursor = end;
    }
    None
}

fn extract_attr(tag: &str, attr_name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let needle = format!("{attr_name}=");
    let pos = lower.find(&needle)? + needle.len();
    let rest = tag[pos..].trim_start();
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        let end = inner.find(quote)?;
        Some(inner[..end].to_string())
    } else {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '>')
            .unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

fn strip_html_to_text(html: &str) -> String {
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len.min(16 * 1024));
    let mut i = 0;
    let mut skip_until_tag: Option<&'static str> = None;

    while i < len {
        if let Some(end_tag) = skip_until_tag {
            if let Some(rel) = find_ascii_case_insensitive(&html[i..], end_tag) {
                i += rel + end_tag.len();
                skip_until_tag = None;
                continue;
            } else {
                break;
            }
        }

        if bytes[i] == b'<' {
            // HTML comment
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                } else {
                    break;
                }
            }
            if let Some(gt) = html[i..].find('>') {
                let tag_raw = &html[i + 1..i + gt];
                let tag_name = tag_raw
                    .trim_start()
                    .trim_start_matches('/')
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let is_closing = tag_raw.trim_start().starts_with('/');

                if !is_closing {
                    skip_until_tag = match tag_name.as_str() {
                        "script" => Some("</script>"),
                        "style" => Some("</style>"),
                        "noscript" => Some("</noscript>"),
                        "svg" => Some("</svg>"),
                        "nav" => Some("</nav>"),
                        "footer" => Some("</footer>"),
                        "head" => Some("</head>"),
                        _ => None,
                    };
                }

                if matches!(
                    tag_name.as_str(),
                    "p" | "div"
                        | "br"
                        | "li"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "tr"
                        | "section"
                        | "article"
                ) {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += gt + 1;
                continue;
            }
        }

        // Advance one UTF-8 char
        let ch = html[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    decode_entities(&out)
}

fn find_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> Option<usize> {
    let lower = haystack.to_ascii_lowercase();
    lower.find(needle_lower)
}

fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&#x27;", "'")
        .replace("&ndash;", "-")
        .replace("&mdash;", "—")
}

fn collapse_whitespace(text: &str, max_chars: usize) -> String {
    let mut lines = Vec::new();
    for raw_line in text.lines() {
        let cleaned: String = raw_line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !cleaned.is_empty() {
            lines.push(cleaned);
        }
    }
    let joined = lines.join("\n");
    if joined.chars().count() <= max_chars {
        joined
    } else {
        joined.chars().take(max_chars).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_public_urls_and_prepends_https() {
        assert_eq!(
            validate_source_url("example.com/menu").unwrap(),
            "https://example.com/menu"
        );
        assert_eq!(
            validate_source_url("https://shop.example.org/faq?a=1").unwrap(),
            "https://shop.example.org/faq?a=1"
        );
    }

    #[test]
    fn blocks_ssrf_targets() {
        for bad in [
            "http://localhost:8080",
            "http://127.0.0.1/admin",
            "http://10.0.0.1/secret",
            "http://192.168.1.1",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/internal",
            "http://[::1]/",
            "http://[fe80::1]/",
            "http://metadata.google.internal/",
            "http://foo.internal/api",
            "file:///etc/passwd",
            "https://user:pass@example.com/",
        ] {
            assert!(
                validate_source_url(bad).is_err(),
                "expected SSRF block for {bad}"
            );
        }
    }

    #[test]
    fn deduplicates_and_caps_urls() {
        let urls = vec![
            "example.com".to_string(),
            "https://example.com/".to_string(),
            "   ".to_string(),
            "https://example.com/faq".to_string(),
        ];
        let out = validate_source_urls(&urls).unwrap();
        assert_eq!(
            out,
            vec![
                "https://example.com/".to_string(),
                "https://example.com/faq".to_string()
            ]
        );
    }

    #[test]
    fn extracts_readable_text_and_strips_boilerplate() {
        let html = r#"
        <html>
          <head>
            <title>Sunrise Bakery &amp; Cafe</title>
            <meta name="description" content="Fresh sourdough &amp; pastries in Indiranagar.">
            <style>.hidden { display: none; }</style>
          </head>
          <body>
            <nav>Home | Menu | Login</nav>
            <main>
              <h1>Welcome</h1>
              <p>Open daily 7am to 8pm.</p>
              <script>alert('ignore me');</script>
            </main>
            <footer>Copyright 2027</footer>
          </body>
        </html>
        "#;
        let text = extract_readable_text(html, 1000);
        assert!(text.contains("Title: Sunrise Bakery & Cafe"));
        assert!(text.contains("Summary: Fresh sourdough & pastries in Indiranagar."));
        assert!(text.contains("Open daily 7am to 8pm."));
        assert!(!text.contains("alert('ignore me')"));
        assert!(!text.contains("Home | Menu | Login"));
        assert!(!text.contains("Copyright 2027"));
    }

    #[test]
    fn parses_browser_rendering_markdown_envelope() {
        let ok = r##"{"success":true,"result":"# Sunrise Bakery\nOpen 7am-8pm"}"##;
        assert_eq!(
            parse_browser_rendering_markdown(ok).unwrap(),
            "# Sunrise Bakery\nOpen 7am-8pm"
        );

        let err = r#"{"success":false,"errors":[{"message":"Navigation timeout"}]}"#;
        assert_eq!(
            parse_browser_rendering_markdown(err).unwrap_err(),
            "Navigation timeout"
        );
    }
}
