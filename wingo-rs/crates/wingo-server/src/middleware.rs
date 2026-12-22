use crate::state::AppState;
use axum::{
    body::Body,
    extract::{ConnectInfo, State},
    http::{HeaderMap, HeaderValue, Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use subtle::ConstantTimeEq;
use wingo_store::auth::{AuditEvent, AuthUser, RBACManager};

#[derive(Clone, Copy, Debug)]
pub struct PeerIp(pub IpAddr);

const PROXY_HEADERS: [&str; 5] = [
    "cf-connecting-ip",
    "cf-ray",
    "x-forwarded-for",
    "forwarded",
    "cf-access-jwt-assertion",
];

pub fn apply_security_headers(resp: &mut Response, correlation_id: &str) {
    let h = resp.headers_mut();
    let pairs = [
        ("X-Correlation-ID", correlation_id),
        ("X-Content-Type-Options", "nosniff"),
        ("X-Frame-Options", "DENY"),
        ("Cache-Control", "no-store"),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),
        ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none';"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
        ("X-XSS-Protection", "1; mode=block"),
    ];
    for (k, v) in pairs {
        if let (Ok(name), Ok(val)) = (
            axum::http::header::HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            h.insert(name, val);
        }
    }
}

pub fn extract_verified_client_key(
    headers: &HeaderMap,
    peer_ip: &str,
    tunnel_secret: &str,
    trust_cf_headers: bool,
) -> (String, bool, bool) {
    let has_proxy_hdr = PROXY_HEADERS
        .iter()
        .any(|name| headers.get(*name).and_then(|v| v.to_str().ok()).is_some_and(|s| !s.trim().is_empty()));
    if !has_proxy_hdr {
        return (peer_ip.to_string(), false, true);
    }

    if !tunnel_secret.is_empty() {
        let provided = headers
            .get("X-WinGo-Tunnel-Secret")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let matches = !provided.is_empty()
            && provided.len() == tunnel_secret.len()
            && bool::from(provided.as_bytes().ct_eq(tunnel_secret.as_bytes()));
        if !matches {
            return (format!("untrusted:{peer_ip}"), true, false);
        }
        let cf_ip = headers
            .get("CF-Connecting-IP")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let xff = headers
            .get("X-Forwarded-For")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return (
            cf_ip.or(xff).unwrap_or(peer_ip).to_string(),
            true,
            true,
        );
    }

    if trust_cf_headers {
        let cf_ip = headers
            .get("CF-Connecting-IP")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let xff = headers
            .get("X-Forwarded-For")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return (
            cf_ip.or(xff).unwrap_or(peer_ip).to_string(),
            true,
            true,
        );
    }

    (format!("proxied:{peer_ip}"), true, true)
}

pub async fn security_middleware(
    State(state): State<Arc<AppState>>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    let t0 = Instant::now();
    let peer_addr = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    let peer_ip = peer_addr.to_string();
    req.extensions_mut().insert(PeerIp(peer_addr));
    let cid = req
        .headers()
        .get("X-Correlation-ID")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string()[..12].to_string());

    let path = req.uri().path().to_string();
    let method = req.method().to_string();
    let (rate_key, has_proxy_hdr, tunnel_authorized) = extract_verified_client_key(
        req.headers(),
        &peer_ip,
        &state.config.tunnel_secret,
        state.config.trust_cf_headers,
    );

    if has_proxy_hdr && !tunnel_authorized {
        let mut resp = (
            StatusCode::FORBIDDEN,
            [("Content-Type", "application/json")],
            r#"{"detail":"Untrusted proxy tunnel credentials"}"#,
        )
            .into_response();
        apply_security_headers(&mut resp, &cid);
        return resp;
    }

    if !path.starts_with("/health") && !state.limiter.allow(&rate_key) {
        let mut resp = (
            StatusCode::TOO_MANY_REQUESTS,
            [("Content-Type", "application/json"), ("Retry-After", "60")],
            r#"{"detail":"Rate limit exceeded"}"#,
        )
            .into_response();
        apply_security_headers(&mut resp, &cid);
        return resp;
    }

    let mut resp = next.run(req).await;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    state.metrics.record_latency_ms(elapsed_ms);
    state.heartbeat("api", true, &format!("{method} {path}"));
    apply_security_headers(&mut resp, &cid);
    resp
}

pub fn extract_api_token(headers: &HeaderMap) -> Option<String> {
    if let Some(val) = headers.get("X-API-Key").and_then(|v| v.to_str().ok()) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(auth) = headers.get("Authorization").and_then(|v| v.to_str().ok())
        && auth.len() > 7
        && auth[..7].eq_ignore_ascii_case("bearer ")
    {
        let trimmed = auth[7..].trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

pub fn authorize_request(
    state: &AppState,
    headers: &HeaderMap,
    peer_ip: IpAddr,
    method: &str,
    path: &str,
    required_role: &str,
) -> Result<AuthUser, (StatusCode, String)> {
    let peer_str = peer_ip.to_string();
    let (_, has_proxy_hdr, tunnel_authorized) = extract_verified_client_key(
        headers,
        &peer_str,
        &state.config.tunnel_secret,
        state.config.trust_cf_headers,
    );
    if has_proxy_hdr && !tunnel_authorized {
        return Err((
            StatusCode::FORBIDDEN,
            r#"{"detail":"Untrusted proxy tunnel credentials."}"#.into(),
        ));
    }

    let is_local = !state.config.hardened_mode && !has_proxy_hdr && peer_ip.is_loopback();
    let param_auth_req = state
        .params
        .get("operations", "auth_required")
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let auth_req = param_auth_req || !is_local;

    if let Some(tok) = extract_api_token(headers) {
        let ident = state
            .rbac
            .authenticate_token(&tok)
            .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, r#"{"detail":"Auth error"}"#.into()))?;
        let Some(user) = ident else {
            state
                .metrics
                .auth_denied_total
                .fetch_add(1, Ordering::Relaxed);
            let act = format!("{method} {path}");
            let _ = state.rbac.log_audit_event(AuditEvent {
                actor: "anonymous",
                role: "none",
                action: &act,
                resource: path,
                status: "denied_invalid_token",
                correlation_id: None,
                details: None,
            });
            return Err((
                StatusCode::UNAUTHORIZED,
                r#"{"detail":"Invalid or disabled API token."}"#.into(),
            ));
        };
        if !RBACManager::has_permission(&user.role, required_role) {
            state
                .metrics
                .auth_denied_total
                .fetch_add(1, Ordering::Relaxed);
            let act = format!("{method} {path}");
            let _ = state.rbac.log_audit_event(AuditEvent {
                actor: &user.username,
                role: &user.role,
                action: &act,
                resource: path,
                status: "denied_insufficient_role",
                correlation_id: None,
                details: None,
            });
            return Err((
                StatusCode::FORBIDDEN,
                format!(
                    r#"{{"detail":"Role '{}' lacks required '{}' privilege."}}"#,
                    user.role, required_role
                ),
            ));
        }
        return Ok(user);
    }

    if auth_req {
        state
            .metrics
            .auth_denied_total
            .fetch_add(1, Ordering::Relaxed);
        let act = format!("{method} {path}");
        let _ = state.rbac.log_audit_event(AuditEvent {
            actor: "anonymous",
            role: "none",
            action: &act,
            resource: path,
            status: "denied_missing_credentials",
            correlation_id: None,
            details: None,
        });
        return Err((
            StatusCode::UNAUTHORIZED,
            r#"{"detail":"Authentication required."}"#.into(),
        ));
    }

    if matches!(method, "POST" | "PUT" | "PATCH" | "DELETE") {
        let sec_fetch = headers
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if sec_fetch == "cross-site" {
            return Err((
                StatusCode::FORBIDDEN,
                r#"{"detail":"Cross-site loopback mutation rejected."}"#.into(),
            ));
        }
        if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) {
            let trimmed = origin.trim();
            if !trimmed.is_empty() {
                let host = reqwest::Url::parse(trimmed)
                    .ok()
                    .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
                    .unwrap_or_default();
                let clean = host.trim_matches(['[', ']']);
                if !matches!(clean, "127.0.0.1" | "localhost" | "::1") {
                    return Err((
                        StatusCode::FORBIDDEN,
                        r#"{"detail":"Cross-origin loopback mutation rejected."}"#.into(),
                    ));
                }
            }
        }
    }

    Ok(AuthUser {
        username: "local_console".into(),
        role: "Admin".into(),
    })
}
