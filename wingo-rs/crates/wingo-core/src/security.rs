use std::net::{IpAddr, Ipv4Addr};
use std::sync::OnceLock;

use regex::{Captures, Regex};

pub fn mask_secret_string(val: &str, keep_start: usize, keep_end: usize) -> String {
    if val.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = val.chars().collect();
    if chars.len() <= keep_start + keep_end + 2 {
        return "********".to_string();
    }
    let start: String = chars[..keep_start].iter().collect();
    let end: String = chars[chars.len() - keep_end..].iter().collect();
    format!("{start}...[REDACTED]...{end}")
}

pub fn sanitize_log_message(msg: &str) -> String {
    static BEARER_RE: OnceLock<Regex> = OnceLock::new();
    static API_KEY_RE: OnceLock<Regex> = OnceLock::new();
    static TG_URL_RE: OnceLock<Regex> = OnceLock::new();
    static TG_TOK_RE: OnceLock<Regex> = OnceLock::new();
    static ASSIGN_RE: OnceLock<Regex> = OnceLock::new();

    if msg.is_empty() {
        return String::new();
    }

    let bearer_re = BEARER_RE
        .get_or_init(|| Regex::new(r"(?i)(?:Bearer|Basic)\s+([A-Za-z0-9_\-./+=]{8,})").unwrap());
    let api_key_re =
        API_KEY_RE.get_or_init(|| Regex::new(r"(?i)(wg_[A-Za-z0-9_\-]{16,})").unwrap());
    let tg_url_re = TG_URL_RE
        .get_or_init(|| Regex::new(r"(?i)(https?://api\.telegram\.org/bot)([^/\s]+)").unwrap());
    let tg_tok_re =
        TG_TOK_RE.get_or_init(|| Regex::new(r"\b(\d{8,12}:[A-Za-z0-9_-]{30,})\b").unwrap());
    let assign_re = ASSIGN_RE.get_or_init(|| {
        Regex::new(
            r#"(?i)(["']?(?:password|passwd|pwd|secret|token|api_key|apikey|x-api-key|access_key|private_key|auth|credentials)["']?\s*[:=]\s*)(?:"([^"]*)"|'([^']*)'|([^\s,'"}]+))"#,
        )
        .unwrap()
    });

    let c1 = bearer_re.replace_all(msg, |caps: &Captures| {
        format!("Bearer {}", mask_secret_string(&caps[1], 2, 2))
    });
    let c2 = api_key_re.replace_all(&c1, |caps: &Captures| mask_secret_string(&caps[1], 3, 2));
    let c3 = tg_url_re.replace_all(&c2, |caps: &Captures| {
        format!("{}{}", &caps[1], mask_secret_string(&caps[2], 2, 2))
    });
    let c4 = tg_tok_re.replace_all(&c3, |caps: &Captures| mask_secret_string(&caps[1], 2, 2));
    let c5 = assign_re.replace_all(&c4, |caps: &Captures| {
        let prefix = &caps[1];
        if caps.get(2).is_some() {
            format!(r#"{prefix}"********""#)
        } else if caps.get(3).is_some() {
            format!("{prefix}'********'")
        } else {
            format!("{prefix}********")
        }
    });
    c5.into_owned()
}

fn is_disallowed_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    let is_cgnat = o[0] == 100 && (64..=127).contains(&o[1]);
    v4.is_private()
        || v4.is_loopback()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_documentation()
        || v4.is_unspecified()
        || v4.is_multicast()
        || is_cgnat
        || o[0] == 0
}

fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_disallowed_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_disallowed_ipv4(mapped);
            }
            let segs = v6.segments();
            let is_ula = (segs[0] & 0xfe00) == 0xfc00;
            let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_ula
                || is_link_local
        }
    }
}

pub fn validate_external_url(url: &str, allow_localhost: bool) -> bool {
    let raw = url.trim();
    if raw.is_empty() || raw.chars().any(char::is_whitespace) {
        return false;
    }
    let Some((scheme_raw, rest)) = raw.split_once("://") else {
        return false;
    };
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }

    let host_only = if let Some(stripped) = authority.strip_prefix('[') {
        let Some((inner, after)) = stripped.split_once(']') else {
            return false;
        };
        if !after.is_empty()
            && !after
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            return false;
        }
        inner
    } else {
        authority.split(':').next().unwrap_or("")
    };

    let clean_host = host_only.trim().trim_end_matches('.').to_ascii_lowercase();
    if clean_host.is_empty() {
        return false;
    }

    if matches!(clean_host.as_str(), "localhost" | "127.0.0.1" | "::1") {
        return allow_localhost;
    }
    if scheme != "https" {
        return false;
    }
    if let Ok(ip) = clean_host.parse::<IpAddr>() {
        return !is_disallowed_ip(ip);
    }
    // Reject octal/hex/shortened IPv4 notations (e.g. 0177.0.0.1, 127.1, 0x7f000001)
    let is_numeric_or_hex_host = clean_host
        .split('.')
        .all(|lbl| !lbl.is_empty() && (lbl.bytes().all(|b| b.is_ascii_digit()) || lbl.starts_with("0x")));
    if is_numeric_or_hex_host {
        return false;
    }
    clean_host.contains('.')
}
