//! Types for native applications.

use async_trait::async_trait;
use bytes::Bytes;
use log::debug;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::Semaphore;

use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::platform::PlatformService;

pub mod vt_processor;

/// Platform service for native applications.
#[derive(Debug, Clone)]
pub struct NativePlatformService {
    http_client: reqwest::Client,
}

#[async_trait]
impl PlatformService for NativePlatformService {
    fn new() -> Self {
        let http_client = reqwest::Client::builder()
            .user_agent("galileo/0.1")
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(20))
            .build()
            .expect("Failed to initialize http client");

        Self { http_client }
    }

    async fn load_image_url(&self, url: &str) -> Result<DecodedImage, GalileoError> {
        let image_source = self.load_from_web(url).await?;
        self.decode_image(image_source).await
    }

    async fn load_bytes_from_url(&self, url: &str) -> Result<Bytes, GalileoError> {
        self.load_from_web(url).await
    }

    async fn decode_image(&self, image_data: Bytes) -> Result<DecodedImage, GalileoError> {
        let permit = decode_semaphore()
            .clone()
            .acquire_owned()
            .await
            .map_err(|error| GalileoError::Generic(error.to_string()))?;

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            DecodedImage::decode(&image_data)
        })
        .await
        .map_err(|error| GalileoError::Generic(error.to_string()))?
    }
}

fn decode_semaphore() -> &'static Arc<Semaphore> {
    static SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();
    SEMAPHORE.get_or_init(|| Arc::new(Semaphore::new(4)))
}

impl NativePlatformService {
    async fn load_from_web(&self, url: &str) -> Result<Bytes, GalileoError> {
        let response = self.http_client.get(url).send().await?;
        if !response.status().is_success() {
            debug!("Failed to load {url}: {}", response.status());
            return Err(GalileoError::IO);
        }

        Ok(response.bytes().await?)
    }
}
