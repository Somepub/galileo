//! Types for native applications.

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use log::debug;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::Semaphore;

use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::platform::PlatformService;

pub mod vt_processor;

/// Creates an HTTP client builder with Galileo's native TLS configuration.
///
/// Applications that make requests outside Galileo's loaders can use this to
/// share the same certificate roots while providing an application-specific
/// user agent and request policies.
pub fn http_client_builder(
    user_agent: impl Into<String>,
) -> Result<reqwest::ClientBuilder, GalileoError> {
    let roots = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|error| GalileoError::Configuration(error.to_string()))?
    .with_root_certificates(roots)
    .with_no_client_auth();

    Ok(reqwest::Client::builder()
        .tls_backend_preconfigured(tls)
        .user_agent(user_agent.into())
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(20)))
}

/// Platform service for native applications.
#[derive(Debug, Clone)]
pub struct NativePlatformService {
    http_client: reqwest::Client,
}

#[async_trait]
impl PlatformService for NativePlatformService {
    fn new() -> Self {
        let http_client = http_client_builder("galileo/0.1")
            .and_then(|builder| builder.build().map_err(GalileoError::from))
            .expect("Failed to initialize http client");

        Self { http_client }
    }

    async fn load_image_url(&self, url: &str) -> Result<DecodedImage, GalileoError> {
        let image_source = self.load_from_web(url, None).await?;
        self.decode_image(image_source).await
    }

    async fn load_bytes_from_url(&self, url: &str) -> Result<Bytes, GalileoError> {
        self.load_from_web(url, None).await
    }

    async fn load_tile_bytes_from_url(&self, url: &str) -> Result<Bytes, GalileoError> {
        self.load_from_web(url, Some(super::MAX_TILE_DOWNLOAD_BYTES))
            .await
    }

    async fn decode_image(&self, image_data: Bytes) -> Result<DecodedImage, GalileoError> {
        self.decode_image_limited(image_data, None).await
    }

    async fn decode_tile_image(&self, image_data: Bytes) -> Result<DecodedImage, GalileoError> {
        self.decode_image_limited(image_data, Some(super::MAX_TILE_IMAGE_DIMENSION))
            .await
    }
}

impl NativePlatformService {
    async fn decode_image_limited(
        &self,
        image_data: Bytes,
        max_dimension: Option<u32>,
    ) -> Result<DecodedImage, GalileoError> {
        if max_dimension.is_some() && image_data.len() > super::MAX_TILE_DOWNLOAD_BYTES {
            return Err(GalileoError::Generic(
                "tile response exceeds size limit".into(),
            ));
        }
        let permit = decode_semaphore()
            .clone()
            .acquire_owned()
            .await
            .map_err(|error| GalileoError::Generic(error.to_string()))?;

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if let Some(max_dimension) = max_dimension {
                DecodedImage::decode_with_max_dimension(&image_data, max_dimension)
            } else {
                DecodedImage::decode(&image_data)
            }
        })
        .await
        .map_err(|error| GalileoError::Generic(error.to_string()))?
    }

    async fn load_from_web(
        &self,
        url: &str,
        max_bytes: Option<usize>,
    ) -> Result<Bytes, GalileoError> {
        let response = self.http_client.get(url).send().await?;
        if !response.status().is_success() {
            debug!("Failed to load {url}: {}", response.status());
            return Err(GalileoError::IO);
        }

        if max_bytes.is_some_and(|max| {
            response
                .content_length()
                .is_some_and(|length| length > max as u64)
        }) {
            return Err(GalileoError::Generic(
                "tile response exceeds size limit".into(),
            ));
        }

        let Some(max_bytes) = max_bytes else {
            return Ok(response.bytes().await?);
        };

        let mut response = response;
        let mut bytes = BytesMut::new();
        while let Some(chunk) = response.chunk().await? {
            if bytes.len().saturating_add(chunk.len()) > max_bytes {
                return Err(GalileoError::Generic(
                    "tile response exceeds size limit".into(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes.freeze())
    }
}

fn decode_semaphore() -> &'static Arc<Semaphore> {
    static SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();
    SEMAPHORE.get_or_init(|| Arc::new(Semaphore::new(4)))
}
