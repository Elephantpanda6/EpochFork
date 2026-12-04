//! Pure-Rust TLS 1.3 helpers (`rustls` + `ring`) with self-signed dev cert generation
//! and pinned BLAKE3 certificate fingerprint verification (zero OpenSSL dependency).

use rcgen::generate_simple_self_signed;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls13_signature, CryptoProvider};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, ServerConfig, SignatureScheme};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TlsError {
    #[error("certificate generation error: {0}")]
    CertGen(String),
    #[error("TLS config error: {0}")]
    Config(String),
    #[error("invalid pinned certificate fingerprint hex: {0}")]
    InvalidFingerprint(String),
}

pub struct ServerTlsMaterial {
    pub config: Arc<ServerConfig>,
    pub cert_blake3_hex: String,
    pub cert_der: Vec<u8>,
}

#[allow(deprecated)]
fn ring_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Generates an ephemeral TLS 1.3 self-signed certificate for `subject_alt_names`
/// (e.g. `["localhost", "127.0.0.1"]`) and returns the `ServerConfig` + pinned BLAKE3 fingerprint.
pub fn generate_tls13_server_config(
    subject_alt_names: Vec<String>,
) -> Result<ServerTlsMaterial, TlsError> {
    let ck = generate_simple_self_signed(subject_alt_names)
        .map_err(|e| TlsError::CertGen(e.to_string()))?;
    let cert_der = ck.cert.der().to_vec();
    let cert_blake3_hex = hex::encode(blake3::hash(&cert_der).as_bytes());
    let key_der = PrivateKeyDer::try_from(ck.key_pair.serialize_der())
        .map_err(|e| TlsError::CertGen(e.to_string()))?;

    let config = ServerConfig::builder_with_provider(ring_provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| TlsError::Config(e.to_string()))?
        .with_no_client_auth()
        .with_single_cert(vec![CertificateDer::from(cert_der.clone())], key_der)
        .map_err(|e| TlsError::Config(e.to_string()))?;

    Ok(ServerTlsMaterial {
        config: Arc::new(config),
        cert_blake3_hex,
        cert_der,
    })
}

#[derive(Debug)]
struct PinnedBlake3Verifier {
    expected_blake3: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for PinnedBlake3Verifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let actual = *blake3::hash(end_entity.as_ref()).as_bytes();
        let mut diff = 0u8;
        for i in 0..32 {
            diff |= actual[i] ^ self.expected_blake3[i];
        }
        if diff == 0 {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::BadSignature,
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::PeerIncompatible(
            rustls::PeerIncompatible::Tls12NotOffered,
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Builds a TLS 1.3-only `ClientConfig` pinning the hub's exact BLAKE3 certificate digest.
pub fn build_tls13_client_config(expected_cert_blake3_hex: &str) -> Result<Arc<ClientConfig>, TlsError> {
    let raw = hex::decode(expected_cert_blake3_hex)
        .map_err(|e| TlsError::InvalidFingerprint(e.to_string()))?;
    if raw.len() != 32 {
        return Err(TlsError::InvalidFingerprint(format!(
            "expected 32-byte BLAKE3 hex (64 chars), got {} bytes",
            raw.len()
        )));
    }
    let mut expected = [0u8; 32];
    expected.copy_from_slice(&raw);

    let provider = ring_provider();
    let verifier = Arc::new(PinnedBlake3Verifier {
        expected_blake3: expected,
        provider: Arc::clone(&provider),
    });

    let cfg = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| TlsError::Config(e.to_string()))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();

    Ok(Arc::new(cfg))
}
