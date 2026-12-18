//! Multi-tenant RBAC policy engine (default-deny, constant-time BLAKE3 token lookup,
//! structured audit events) and atomic reloadable TLS 1.3 cert + CA trust store.

use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use epochfork_core::validate_path_component;
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::ServerConfig;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, RwLock};
use thiserror::Error;

/// Errors returned by RBAC policy evaluation and TLS certificate hot-reloading.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SecurityError {
    #[error("invalid security configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid principal definition: {0}")]
    InvalidPrincipal(String),
    #[error("token registry limit reached (max {max})")]
    TokenLimitReached { max: usize },
    #[error("authentication failed: unknown or revoked token")]
    Unauthenticated,
    #[error("access denied for subject '{subject}' (tenant '{principal_tenant}') on tenant '{target_tenant}' perm={perm:?} resource={resource:?}: {reason}")]
    AccessDenied {
        subject: String,
        principal_tenant: String,
        target_tenant: String,
        perm: Permission,
        resource: Option<String>,
        reason: String,
    },
    #[error("invalid PEM or certificate bundle: {0}")]
    InvalidCertBundle(String),
    #[error("TLS ServerConfig validation failed: {0}")]
    TlsConfig(String),
    #[error("failpoint injected: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    Invariant(String),
}

/// Principle-of-least-privilege tenant role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Role {
    Admin,
    Trainer,
    Reader,
    Auditor,
}

/// Fine-grained hub operation permission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Permission {
    ReadView,
    WriteView,
    ReadCkpt,
    WriteCkpt,
    ManageBranches,
    ReadTelemetry,
}

impl Role {
    /// Evaluates whether `self` includes `perm` (default-deny).
    pub fn allows(self, perm: Permission) -> bool {
        match self {
            Self::Admin => true,
            Self::Trainer => matches!(
                perm,
                Permission::ReadView
                    | Permission::ReadCkpt
                    | Permission::WriteCkpt
                    | Permission::ManageBranches
                    | Permission::ReadTelemetry
            ),
            Self::Reader => matches!(
                perm,
                Permission::ReadView | Permission::ReadCkpt | Permission::ReadTelemetry
            ),
            Self::Auditor => matches!(perm, Permission::ReadTelemetry),
        }
    }
}

/// Authenticated multi-tenant identity with explicit run and view allowlists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantPrincipal {
    pub tenant_id: String,
    pub subject: String,
    pub role: Role,
    #[serde(default)]
    pub allowed_runs: Vec<String>,
    #[serde(default)]
    pub allowed_views: Vec<String>,
}

impl TenantPrincipal {
    /// Validates tenant ID, subject, and resource allowlist entries.
    pub fn validate(&self) -> Result<(), SecurityError> {
        validate_path_component("tenant_id", &self.tenant_id)
            .map_err(|e| SecurityError::InvalidPrincipal(e.to_string()))?;
        if self.subject.trim().is_empty() || self.subject.len() > 256 {
            return Err(SecurityError::InvalidPrincipal(
                "subject must be 1..=256 non-whitespace characters".to_string(),
            ));
        }
        for run in &self.allowed_runs {
            if run != "*" {
                validate_path_component("allowed_run", run)
                    .map_err(|e| SecurityError::InvalidPrincipal(e.to_string()))?;
            }
        }
        for view in &self.allowed_views {
            if view != "*" {
                validate_path_component("allowed_view", view)
                    .map_err(|e| SecurityError::InvalidPrincipal(e.to_string()))?;
            }
        }
        Ok(())
    }

    fn allows_list_item(list: &[String], resource: &str) -> bool {
        list.iter().any(|entry| entry == "*" || entry == resource)
    }
}

/// Configuration for [`RbacPolicyEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RbacConfig {
    /// Must remain `true`; default-allow is rejected at validation time.
    pub default_deny: bool,
    /// Upper bound on registered bearer token digests.
    pub max_tokens: usize,
    /// Emit an audit diagnostic event on every authorization decision.
    pub audit_all_decisions: bool,
}

impl Default for RbacConfig {
    fn default() -> Self {
        Self {
            default_deny: true,
            max_tokens: 10_000,
            audit_all_decisions: true,
        }
    }
}

impl RbacConfig {
    /// Validates RBAC engine invariants (enforcing fail-closed default-deny).
    pub fn validate(&self) -> Result<(), SecurityError> {
        if !self.default_deny {
            return Err(SecurityError::InvalidConfig(
                "RbacConfig::default_deny must be true (fail-closed policy)".to_string(),
            ));
        }
        if self.max_tokens == 0 || self.max_tokens > 1_000_000 {
            return Err(SecurityError::InvalidConfig(format!(
                "max_tokens must be in 1..=1_000_000, got {}",
                self.max_tokens
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct TokenBinding {
    digest: [u8; 32],
    principal: TenantPrincipal,
}

/// Derives a domain-separated BLAKE3 digest for bearer token storage and constant-time lookup.
pub fn hash_rbac_token(raw_token: &str) -> [u8; 32] {
    blake3::derive_key("epochfork.net.v2.rbac.token", raw_token.as_bytes())
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Default-deny multi-tenant RBAC engine with constant-time BLAKE3 token lookup
/// and structured audit event recording via `epochfork_core::debug::record_event`.
pub struct RbacPolicyEngine {
    config: RbacConfig,
    tokens: RwLock<Vec<TokenBinding>>,
}

impl RbacPolicyEngine {
    /// Creates an empty validated `RbacPolicyEngine`.
    pub fn new(config: RbacConfig) -> Result<Self, SecurityError> {
        config.validate()?;
        Ok(Self {
            config,
            tokens: RwLock::new(Vec::new()),
        })
    }

    /// Returns the active [`RbacConfig`].
    pub fn config(&self) -> &RbacConfig {
        &self.config
    }

    /// Registers a bearer token mapped to `principal`, storing only its BLAKE3 digest.
    pub fn register_token(
        &self,
        raw_token: &str,
        principal: TenantPrincipal,
    ) -> Result<[u8; 32], SecurityError> {
        if raw_token.is_empty() {
            return Err(SecurityError::InvalidConfig(
                "bearer token must not be empty".to_string(),
            ));
        }
        principal.validate()?;
        let digest = hash_rbac_token(raw_token);

        let mut guard = self.tokens.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.iter_mut().find(|entry| ct_eq_32(&entry.digest, &digest)) {
            existing.principal = principal.clone();
        } else {
            if guard.len() >= self.config.max_tokens {
                return Err(SecurityError::TokenLimitReached {
                    max: self.config.max_tokens,
                });
            }
            guard.push(TokenBinding {
                digest,
                principal: principal.clone(),
            });
        }

        record_event(
            "net_v2.security",
            "register_token",
            format!(
                "tenant={} subject={} role={:?}",
                principal.tenant_id, principal.subject, principal.role
            ),
            true,
        );
        Ok(digest)
    }

    /// Revokes a token by its BLAKE3 digest. Returns `true` if a binding was removed.
    pub fn revoke_token_digest(&self, digest: &[u8; 32]) -> bool {
        let mut guard = self.tokens.write().unwrap_or_else(|e| e.into_inner());
        let before = guard.len();
        guard.retain(|entry| !ct_eq_32(&entry.digest, digest));
        let removed = guard.len() < before;
        record_event(
            "net_v2.security",
            "revoke_token",
            format!("removed={removed}"),
            removed,
        );
        removed
    }

    /// Returns the number of currently registered token digests.
    pub fn token_count(&self) -> usize {
        self.tokens
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Authenticates `raw_token` by scanning all stored BLAKE3 digests in constant time
    /// (without early-exit timing leaks).
    pub fn authenticate(&self, raw_token: &str) -> Result<TenantPrincipal, SecurityError> {
        if raw_token.is_empty() {
            record_event(
                "net_v2.security",
                "authenticate",
                "empty token rejected",
                false,
            );
            return Err(SecurityError::Unauthenticated);
        }
        let query = hash_rbac_token(raw_token);
        let guard = self.tokens.read().unwrap_or_else(|e| e.into_inner());

        // Scan every entry without short-circuiting to avoid index-dependent timing leaks.
        let mut matched_idx: usize = 0;
        let mut matched_flag: u8 = 0;
        for (idx, entry) in guard.iter().enumerate() {
            let eq = u8::from(ct_eq_32(&entry.digest, &query));
            // Branchless conditional selection of the matching index.
            let mask = 0usize.wrapping_sub(eq as usize);
            matched_idx = (matched_idx & !mask) | (idx & mask);
            matched_flag |= eq;
        }

        if matched_flag != 0 {
            let principal = guard[matched_idx].principal.clone();
            if self.config.audit_all_decisions {
                record_event(
                    "net_v2.security",
                    "authenticate",
                    format!(
                        "tenant={} subject={} role={:?}",
                        principal.tenant_id, principal.subject, principal.role
                    ),
                    true,
                );
            }
            Ok(principal)
        } else {
            record_event(
                "net_v2.security",
                "authenticate",
                "unknown or revoked token",
                false,
            );
            Err(SecurityError::Unauthenticated)
        }
    }

    /// Evaluates scoped access for `principal` on `target_tenant`, `perm`, and optional
    /// resource name (`view` for view permissions, `run_id` for checkpoint/branch/telemetry).
    ///
    /// Enforces strict tenant isolation and default-deny semantics.
    pub fn authorize(
        &self,
        principal: &TenantPrincipal,
        target_tenant: &str,
        perm: Permission,
        resource: Option<&str>,
    ) -> Result<(), SecurityError> {
        check_failpoint("net_v2.security.authorize").map_err(SecurityError::Failpoint)?;
        check_invariant(
            "net_v2.security",
            self.config.default_deny,
            "RBAC engine must operate in default-deny mode",
        )
        .map_err(SecurityError::Invariant)?;

        let deny = |reason: &str| -> Result<(), SecurityError> {
            record_event(
                "net_v2.security",
                "rbac_decision",
                format!(
                    "DENY subject={} principal_tenant={} target_tenant={} role={:?} perm={:?} resource={:?} reason={}",
                    principal.subject,
                    principal.tenant_id,
                    target_tenant,
                    principal.role,
                    perm,
                    resource,
                    reason
                ),
                false,
            );
            Err(SecurityError::AccessDenied {
                subject: principal.subject.clone(),
                principal_tenant: principal.tenant_id.clone(),
                target_tenant: target_tenant.to_string(),
                perm,
                resource: resource.map(ToString::to_string),
                reason: reason.to_string(),
            })
        };

        // 1. Strict multi-tenant isolation (even Admin is bound to their own tenant).
        if principal.tenant_id != target_tenant {
            return deny("cross-tenant access denied");
        }

        // 2. Role-to-permission check.
        if !principal.role.allows(perm) {
            return deny("role lacks required permission");
        }

        // 3. Resource-level scoping (default-deny for non-Admin principals).
        match perm {
            Permission::ReadView | Permission::WriteView => {
                if principal.role != Role::Admin {
                    match resource {
                        Some(view)
                            if TenantPrincipal::allows_list_item(&principal.allowed_views, view) => {}
                        Some(_) => return deny("view not in principal allowed_views"),
                        None => return deny("missing view scope for non-admin principal"),
                    }
                }
            }
            Permission::ReadCkpt | Permission::WriteCkpt | Permission::ManageBranches => {
                if principal.role != Role::Admin {
                    match resource {
                        Some(run)
                            if TenantPrincipal::allows_list_item(&principal.allowed_runs, run) => {}
                        Some(_) => return deny("run not in principal allowed_runs"),
                        None => return deny("missing run scope for non-admin principal"),
                    }
                }
            }
            Permission::ReadTelemetry => {
                if let Some(run) = resource {
                    if principal.role != Role::Admin
                        && principal.role != Role::Auditor
                        && !TenantPrincipal::allows_list_item(&principal.allowed_runs, run)
                    {
                        return deny("telemetry run scope not in principal allowed_runs");
                    }
                }
            }
        }

        if self.config.audit_all_decisions {
            record_event(
                "net_v2.security",
                "rbac_decision",
                format!(
                    "ALLOW subject={} tenant={} role={:?} perm={:?} resource={:?}",
                    principal.subject, principal.tenant_id, principal.role, perm, resource
                ),
                true,
            );
        }
        Ok(())
    }

    /// Convenience helper combining constant-time token authentication and RBAC authorization.
    pub fn authenticate_and_authorize(
        &self,
        raw_token: &str,
        target_tenant: &str,
        perm: Permission,
        resource: Option<&str>,
    ) -> Result<TenantPrincipal, SecurityError> {
        let principal = self.authenticate(raw_token)?;
        self.authorize(&principal, target_tenant, perm, resource)?;
        Ok(principal)
    }
}

/// Encodes DER bytes into a standard 64-column PEM block (zero external crate dependency).
pub fn encode_pem(label: &str, der: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::with_capacity((der.len().div_ceil(3)) * 4);
    let mut i = 0usize;
    while i < der.len() {
        let b0 = der[i];
        let b1 = if i + 1 < der.len() { der[i + 1] } else { 0 };
        let b2 = if i + 2 < der.len() { der[i + 2] } else { 0 };
        let triple = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        b64.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        b64.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if i + 1 < der.len() {
            b64.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            b64.push('=');
        }
        if i + 2 < der.len() {
            b64.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            b64.push('=');
        }
        i += 3;
    }

    let mut out = String::with_capacity(b64.len() + label.len() * 2 + 48);
    out.push_str("-----BEGIN ");
    out.push_str(label);
    out.push_str("-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        if let Ok(line) = std::str::from_utf8(chunk) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str("-----END ");
    out.push_str(label);
    out.push_str("-----\n");
    out
}

fn decode_base64_strict(input: &str) -> Result<Vec<u8>, SecurityError> {
    let mut clean = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if matches!(b, b'\r' | b'\n' | b' ' | b'\t') {
            continue;
        }
        clean.push(b);
    }
    if clean.is_empty() || clean.len() % 4 != 0 {
        return Err(SecurityError::InvalidCertBundle(
            "invalid base64 length in PEM block".to_string(),
        ));
    }

    let decode_val = |c: u8| -> Result<u8, SecurityError> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(SecurityError::InvalidCertBundle(format!(
                "invalid base64 character byte {c:#04x}"
            ))),
        }
    };

    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let total_chunks = clean.len() / 4;
    for (chunk_idx, chunk) in clean.chunks_exact(4).enumerate() {
        let is_last = chunk_idx + 1 == total_chunks;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 || pad3) && !is_last {
            return Err(SecurityError::InvalidCertBundle(
                "unexpected base64 padding before final quantum".to_string(),
            ));
        }
        if pad2 && !pad3 {
            return Err(SecurityError::InvalidCertBundle(
                "malformed base64 padding".to_string(),
            ));
        }

        let v0 = decode_val(chunk[0])?;
        let v1 = decode_val(chunk[1])?;
        let v2 = if pad2 { 0 } else { decode_val(chunk[2])? };
        let v3 = if pad3 { 0 } else { decode_val(chunk[3])? };

        let triple = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.push(((triple >> 16) & 0xFF) as u8);
        if !pad2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if !pad3 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn parse_pem_blocks(pem: &str, allowed_labels: &[&str]) -> Result<Vec<Vec<u8>>, SecurityError> {
    let mut results = Vec::new();
    let mut current_label: Option<&str> = None;
    let mut body = String::new();

    for raw_line in pem.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("-----BEGIN ") {
            if current_label.is_some() {
                return Err(SecurityError::InvalidCertBundle(
                    "nested BEGIN marker in PEM".to_string(),
                ));
            }
            let Some(label) = rest.strip_suffix("-----") else {
                return Err(SecurityError::InvalidCertBundle(
                    "malformed BEGIN PEM marker".to_string(),
                ));
            };
            if !allowed_labels.iter().any(|&allowed| allowed == label) {
                return Err(SecurityError::InvalidCertBundle(format!(
                    "unexpected PEM label '{label}'"
                )));
            }
            current_label = Some(label);
            body.clear();
        } else if let Some(rest) = line.strip_prefix("-----END ") {
            let Some(active) = current_label.take() else {
                return Err(SecurityError::InvalidCertBundle(
                    "unmatched END marker in PEM".to_string(),
                ));
            };
            let Some(label) = rest.strip_suffix("-----") else {
                return Err(SecurityError::InvalidCertBundle(
                    "malformed END PEM marker".to_string(),
                ));
            };
            if label != active {
                return Err(SecurityError::InvalidCertBundle(format!(
                    "mismatched PEM markers: BEGIN '{active}' vs END '{label}'"
                )));
            }
            let der = decode_base64_strict(&body)?;
            if der.first() != Some(&0x30) {
                return Err(SecurityError::InvalidCertBundle(
                    "decoded DER payload does not start with ASN.1 SEQUENCE (0x30)".to_string(),
                ));
            }
            results.push(der);
            body.clear();
        } else if current_label.is_some() {
            body.push_str(line);
        } else {
            return Err(SecurityError::InvalidCertBundle(
                "unexpected data outside PEM markers".to_string(),
            ));
        }
    }

    if current_label.is_some() {
        return Err(SecurityError::InvalidCertBundle(
            "unterminated PEM block (missing END marker)".to_string(),
        ));
    }
    if results.is_empty() {
        return Err(SecurityError::InvalidCertBundle(
            "no valid PEM blocks found".to_string(),
        ));
    }
    Ok(results)
}

#[allow(deprecated)]
fn ring_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Input bundle for initializing or atomically hot-reloading [`ReloadableCertStore`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CertBundleConfig {
    pub cert_pem: String,
    pub key_pem: String,
    pub client_ca_fingerprints: Vec<[u8; 32]>,
}

impl CertBundleConfig {
    /// Validates structural PEM integrity, DER decoding, and TLS 1.3 key-pair consistency.
    pub fn validate(&self) -> Result<(), SecurityError> {
        let _ = build_validated_material(self)?;
        Ok(())
    }
}

struct ValidatedCertMaterial {
    server_config: Arc<ServerConfig>,
    server_cert_fingerprint: [u8; 32],
    cert_pem: String,
    key_pem: String,
    client_ca_fingerprints: Vec<[u8; 32]>,
}

fn build_validated_material(
    bundle: &CertBundleConfig,
) -> Result<ValidatedCertMaterial, SecurityError> {
    let cert_ders = parse_pem_blocks(&bundle.cert_pem, &["CERTIFICATE"])?;
    let key_ders = parse_pem_blocks(
        &bundle.key_pem,
        &["PRIVATE KEY", "EC PRIVATE KEY", "RSA PRIVATE KEY"],
    )?;
    if key_ders.len() != 1 {
        return Err(SecurityError::InvalidCertBundle(format!(
            "expected exactly 1 private key PEM block, got {}",
            key_ders.len()
        )));
    }

    let server_cert_fingerprint = *blake3::hash(&cert_ders[0]).as_bytes();
    let cert_chain: Vec<CertificateDer<'static>> = cert_ders
        .into_iter()
        .map(CertificateDer::from)
        .collect();
    let key_der = PrivateKeyDer::try_from(key_ders[0].clone())
        .map_err(|e| SecurityError::InvalidCertBundle(format!("invalid private key DER: {e}")))?;

    // Validate the certificate chain & private key pair using rustls TLS 1.3 builder.
    // Fails closed if the private key does not match the leaf cert's public key or is corrupt.
    let server_config = ServerConfig::builder_with_provider(ring_provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| SecurityError::TlsConfig(e.to_string()))?
        .with_no_client_auth()
        .with_single_cert(cert_chain, key_der)
        .map_err(|e| SecurityError::TlsConfig(e.to_string()))?;

    Ok(ValidatedCertMaterial {
        server_config: Arc::new(server_config),
        server_cert_fingerprint,
        cert_pem: bundle.cert_pem.clone(),
        key_pem: bundle.key_pem.clone(),
        client_ca_fingerprints: bundle.client_ca_fingerprints.clone(),
    })
}

/// Immutable diagnostic snapshot of [`ReloadableCertStore`] state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertStoreSnapshot {
    pub generation: u64,
    pub server_cert_fingerprint: [u8; 32],
    pub client_ca_fingerprints: Vec<[u8; 32]>,
}

struct CertStoreInner {
    generation: u64,
    material: ValidatedCertMaterial,
}

/// Thread-safe `RwLock` wrapper supporting atomic hot-reload of server TLS cert/key PEMs
/// and client CA trust bundle fingerprints, with generation counter and rollback on invalid cert.
pub struct ReloadableCertStore {
    inner: RwLock<CertStoreInner>,
}

impl ReloadableCertStore {
    /// Initializes the store from a validated [`CertBundleConfig`] at generation `1`.
    pub fn new(initial: CertBundleConfig) -> Result<Self, SecurityError> {
        let material = build_validated_material(&initial)?;
        let fp_hex = hex::encode(material.server_cert_fingerprint);
        record_event(
            "net_v2.security",
            "cert_store_init",
            format!(
                "generation=1 cert_fp={} ca_count={}",
                fp_hex,
                material.client_ca_fingerprints.len()
            ),
            true,
        );
        Ok(Self {
            inner: RwLock::new(CertStoreInner {
                generation: 1,
                material,
            }),
        })
    }

    /// Atomically validates `next` and swaps the active TLS material + CA trust bundle,
    /// incrementing the generation counter.
    ///
    /// On ANY validation failure or injected failpoint (`"net_v2.security.cert_reload"`),
    /// the existing generation, `ServerConfig`, PEMs, and CA fingerprints remain completely
    /// untouched (atomic rollback).
    pub fn reload(&self, next: CertBundleConfig) -> Result<u64, SecurityError> {
        check_failpoint("net_v2.security.cert_reload").map_err(SecurityError::Failpoint)?;

        // Validate completely BEFORE acquiring write lock so failures cannot leave partial state.
        let validated = match build_validated_material(&next) {
            Ok(m) => m,
            Err(err) => {
                record_event(
                    "net_v2.security",
                    "cert_reload_rollback",
                    format!("reason={err}"),
                    false,
                );
                return Err(err);
            }
        };

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let new_gen = guard.generation.saturating_add(1);
        let fp_hex = hex::encode(validated.server_cert_fingerprint);
        let ca_count = validated.client_ca_fingerprints.len();
        guard.generation = new_gen;
        guard.material = validated;

        record_event(
            "net_v2.security",
            "cert_reload_commit",
            format!("generation={new_gen} cert_fp={fp_hex} ca_count={ca_count}"),
            true,
        );
        Ok(new_gen)
    }

    /// Returns the current monotonically increasing reload generation.
    pub fn generation(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .generation
    }

    /// Returns the active TLS 1.3 `ServerConfig`.
    pub fn server_config(&self) -> Arc<ServerConfig> {
        Arc::clone(
            &self
                .inner
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .material
                .server_config,
        )
    }

    /// Returns the active leaf certificate BLAKE3 fingerprint.
    pub fn server_cert_fingerprint(&self) -> [u8; 32] {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .material
            .server_cert_fingerprint
    }

    /// Returns a cloned copy of the active server certificate and key PEMs.
    pub fn active_pems(&self) -> (String, String) {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        (
            guard.material.cert_pem.clone(),
            guard.material.key_pem.clone(),
        )
    }

    /// Returns a snapshot of current generation, server fingerprint, and trusted CA fingerprints.
    pub fn snapshot(&self) -> CertStoreSnapshot {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        CertStoreSnapshot {
            generation: guard.generation,
            server_cert_fingerprint: guard.material.server_cert_fingerprint,
            client_ca_fingerprints: guard.material.client_ca_fingerprints.clone(),
        }
    }

    /// Checks in constant time whether `client_ca_der`'s BLAKE3 digest is in the active trust bundle.
    pub fn is_trusted_client_ca_der(&self, client_ca_der: &[u8]) -> bool {
        let digest = *blake3::hash(client_ca_der).as_bytes();
        self.is_trusted_client_ca_fingerprint(&digest)
    }

    /// Checks in constant time whether `fingerprint` is in the active client CA trust bundle.
    pub fn is_trusted_client_ca_fingerprint(&self, fingerprint: &[u8; 32]) -> bool {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let mut matched = 0u8;
        for trusted in &guard.material.client_ca_fingerprints {
            matched |= u8::from(ct_eq_32(trusted, fingerprint));
        }
        matched != 0
    }
}
