use crate::connection::{scoped_connection, StoreError};
use crate::schema::{initialize_schema, table_exists};
use duckdb::params;
use hmac::Hmac;
use pbkdf2::pbkdf2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use subtle::ConstantTimeEq;
use uuid::Uuid;

const PBKDF2_ITERATIONS: u32 = 120_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthUser {
    pub username: String,
    pub role: String,
}

#[derive(Debug, Clone)]
pub struct AuditEvent<'a> {
    pub actor: &'a str,
    pub role: &'a str,
    pub action: &'a str,
    pub resource: &'a str,
    pub status: &'a str,
    pub correlation_id: Option<&'a str>,
    pub details: Option<&'a serde_json::Value>,
}

pub fn hash_password(password: &str, salt: Option<&str>) -> String {
    let salt_hex = match salt {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => Uuid::new_v4().simple().to_string(),
    };
    let mut dk = [0u8; 32];
    pbkdf2::<Hmac<Sha256>>(
        password.as_bytes(),
        salt_hex.as_bytes(),
        PBKDF2_ITERATIONS,
        &mut dk,
    )
    .expect("valid HMAC key length");
    format!("pbkdf2_sha256${salt_hex}${}", hex::encode(dk))
}

pub fn verify_password(password: &str, stored: &str) -> bool {
    let mut parts = stored.splitn(3, '$');
    let (Some(algo), Some(salt_hex), Some(expected_hex)) =
        (parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    if algo != "pbkdf2_sha256" || salt_hex.is_empty() {
        return false;
    }
    let candidate = hash_password(password, Some(salt_hex));
    let Some((_, _, cand_hex)) = candidate
        .split_once('$')
        .and_then(|(_, rest)| rest.split_once('$').map(|(s, h)| (algo, s, h)))
    else {
        return false;
    };
    cand_hex.len() == expected_hex.len()
        && bool::from(cand_hex.as_bytes().ct_eq(expected_hex.as_bytes()))
}

pub fn hash_api_token(token: &str) -> String {
    hex::encode(Sha256::digest(token.as_bytes()))
}

pub struct RBACManager {
    pub db_path: PathBuf,
}

impl RBACManager {
    pub fn new(db_path: PathBuf) -> Self {
        Self { db_path }
    }

    pub fn has_permission(user_role: &str, required_role: &str) -> bool {
        let rank = |r: &str| match r {
            "Viewer" => 1,
            "Operator" => 2,
            "Admin" => 3,
            _ => 0,
        };
        rank(user_role) >= rank(required_role)
    }

    pub fn create_or_update_user(
        &self,
        username: &str,
        role: &str,
        password: Option<&str>,
        api_token: Option<&str>,
    ) -> Result<(AuthUser, String), StoreError> {
        let clean_user = username.trim();
        if clean_user.is_empty() || !matches!(role, "Viewer" | "Operator" | "Admin") {
            return Err(StoreError::Validation(format!(
                "Invalid username or role '{role}' (allowed: Viewer, Operator, Admin)"
            )));
        }
        let pw_raw = password
            .map(str::to_string)
            .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
        let pw_hash = hash_password(&pw_raw, None);
        let raw_token = api_token
            .map(str::to_string)
            .unwrap_or_else(|| format!("wg_{}", Uuid::new_v4().simple()));
        let tok_hash = hash_api_token(&raw_token);

        scoped_connection(&self.db_path, false, 8.0, |conn| {
            initialize_schema(conn)?;
            conn.execute(
                "INSERT OR REPLACE INTO users_rbac (username, role, password_hash, api_token_hash, enabled, updated_at)
                 VALUES (?, ?, ?, ?, TRUE, current_timestamp)",
                params![clean_user, role, &pw_hash, &tok_hash],
            )?;
            Ok(())
        })?;

        Ok((
            AuthUser {
                username: clean_user.to_string(),
                role: role.to_string(),
            },
            raw_token,
        ))
    }

    pub fn authenticate_token(&self, token: &str) -> Result<Option<AuthUser>, StoreError> {
        let trimmed = token.trim();
        if trimmed.is_empty() || !self.db_path.exists() {
            return Ok(None);
        }
        let thash = hash_api_token(trimmed);
        scoped_connection(&self.db_path, true, 5.0, |conn| {
            if !table_exists(conn, "users_rbac")? {
                return Ok(None);
            }
            let res = conn.query_row(
                "SELECT username, role FROM users_rbac WHERE api_token_hash = ? AND enabled = TRUE",
                [&thash],
                |r| {
                    Ok(AuthUser {
                        username: r.get(0)?,
                        role: r.get(1)?,
                    })
                },
            );
            match res {
                Ok(u) => Ok(Some(u)),
                Err(duckdb::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(StoreError::DuckDb(e)),
            }
        })
    }

    pub fn authenticate_password(
        &self,
        username: &str,
        password: &str,
    ) -> Result<Option<AuthUser>, StoreError> {
        if !self.db_path.exists() {
            return Ok(None);
        }
        let clean = username.trim();
        scoped_connection(&self.db_path, true, 5.0, |conn| {
            if !table_exists(conn, "users_rbac")? {
                return Ok(None);
            }
            let res: Result<(String, String, String), duckdb::Error> = conn.query_row(
                "SELECT username, role, password_hash FROM users_rbac WHERE username = ? AND enabled = TRUE",
                [clean],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            );
            match res {
                Ok((uname, role, pw_hash)) if verify_password(password, &pw_hash) => {
                    Ok(Some(AuthUser {
                        username: uname,
                        role,
                    }))
                }
                Ok(_) | Err(duckdb::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(StoreError::DuckDb(e)),
            }
        })
    }

    pub fn log_audit_event(&self, evt: AuditEvent<'_>) -> Result<String, StoreError> {
        let eid = format!("aud_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let details_json = evt
            .details
            .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".into()))
            .unwrap_or_else(|| "{}".into());
        scoped_connection(&self.db_path, false, 5.0, |conn| {
            initialize_schema(conn)?;
            conn.execute(
                "INSERT INTO audit_events (event_id, actor, role, action, resource, correlation_id, status, details_json)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    &eid,
                    evt.actor,
                    evt.role,
                    evt.action,
                    evt.resource,
                    evt.correlation_id.unwrap_or(""),
                    evt.status,
                    &details_json
                ],
            )?;
            Ok(())
        })?;
        Ok(eid)
    }
}
