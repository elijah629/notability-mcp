//! Fetch client-provided attachments only from administrator-approved HTTPS hosts.
use crate::config::Config;
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    io::Write,
    net::{IpAddr, Ipv4Addr},
    time::Duration,
};

pub const LIMIT: usize = 64 * 1024 * 1024;

#[derive(Deserialize, JsonSchema)]
pub struct Attachment {
    /// Temporary client-provided download URL.
    pub download_url: String,
    pub file_id: String,
    pub mime_type: Option<String>,
    pub file_name: Option<String>,
}

// Deliberately accept only publicly routed IPv4 addresses; pin the resolved
// address to avoid DNS rebinding. IPv6-only hosts are not supported.
fn public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !ip.is_private()
        && !ip.is_loopback()
        && !ip.is_link_local()
        && !ip.is_multicast()
        && !ip.is_broadcast()
        && !ip.is_unspecified()
        && a != 0
        && a < 224
        && !(a == 100 && (64..=127).contains(&b))
        && !(a == 192 && (b == 0 || (b == 88 && c == 99)))
        && !(a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100)))
        && !(a == 203 && b == 0 && c == 113)
}

fn trusted_host(host: &str, configured: &[String]) -> bool {
    let host = host.to_ascii_lowercase();
    if configured.iter().any(|h| h.eq_ignore_ascii_case(&host)) {
        return true;
    }
    if host == "files.oaiusercontent.com" {
        return true;
    }
    // These regional attachment hosts are within OpenAI's own DNS domain.
    // Shared storage providers (e.g. Azure Blob) still require exact entries.
    host.strip_suffix(".oaiusercontent.com")
        .and_then(|label| label.strip_prefix("sdmntpr"))
        .is_some_and(|region| {
            !region.is_empty()
                && region
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        })
}

fn validate_url(url: &reqwest::Url, configured: &[String]) -> Result<String> {
    let host = url
        .domain()
        .context("Attachment must use a DNS hostname")?
        .to_owned();
    ensure!(
        url.scheme() == "https"
            && url.port_or_known_default() == Some(443)
            && url.username().is_empty()
            && url.password().is_none()
            && url.fragment().is_none(),
        "Expected HTTPS attachment URL"
    );
    ensure!(
        trusted_host(&host, configured),
        "Attachment host '{host}' is not configured in mcp.upload_hosts"
    );
    Ok(host)
}

async fn request(url: reqwest::Url, configured: &[String]) -> Result<reqwest::Response> {
    let host = validate_url(&url, configured)?;
    let addresses: Vec<_> = tokio::time::timeout(
        Duration::from_secs(10),
        tokio::net::lookup_host((host.as_str(), 443)),
    )
    .await??
    .collect();
    ensure!(
        !addresses.is_empty()
            && addresses.iter().all(|a| match a.ip() {
                IpAddr::V4(ip) => public_v4(ip),
                IpAddr::V6(_) => true,
            }),
        "Attachment host resolves to a prohibited address"
    );
    let address = addresses
        .into_iter()
        .find(|a| matches!(a.ip(),IpAddr::V4(ip) if public_v4(ip)))
        .context("Attachment host needs a public IPv4 address")?;
    let client = reqwest::Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .resolve(&host, address)
        .timeout(Duration::from_secs(90))
        .build()?;
    client
        .get(url)
        .send()
        .await
        .map_err(|_| anyhow::anyhow!("Attachment download failed"))
}

pub async fn fetch(config: &Config, file: Attachment) -> Result<tempfile::NamedTempFile> {
    let mut url = reqwest::Url::parse(&file.download_url).context("Invalid attachment URL")?;
    let mut redirects = 0;
    let mut response = loop {
        let response = request(url.clone(), &config.upload_hosts).await?;
        if response.status().is_success() {
            break response;
        }
        ensure!(
            matches!(response.status().as_u16(), 301 | 302 | 303 | 307 | 308),
            "Attachment download was rejected"
        );
        ensure!(redirects < 4, "Too many attachment redirects");
        let next = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .context("Attachment redirect has no valid destination")?;
        url = url
            .join(next)
            .context("Invalid attachment redirect destination")?;
        redirects += 1;
    };
    ensure!(
        response.content_length().is_none_or(|n| n <= LIMIT as u64),
        "Attachment exceeds 64 MiB"
    );
    let mut tmp = tempfile::NamedTempFile::new_in(&config.output)?;
    let mut total = 0usize;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| anyhow::anyhow!("Attachment download interrupted"))?
    {
        total = total
            .checked_add(chunk.len())
            .context("Attachment too large")?;
        ensure!(total <= LIMIT, "Attachment exceeds 64 MiB");
        tmp.write_all(&chunk)?;
    }
    tmp.flush()?;
    Ok(tmp)
}

pub async fn pdf(config: &Config, file: Attachment) -> Result<tempfile::NamedTempFile> {
    let mut tmp = fetch(config, file).await?;
    use std::io::{Read, Seek};
    let mut magic = [0; 5];
    tmp.as_file_mut().rewind()?;
    tmp.as_file_mut().read_exact(&mut magic)?;
    ensure!(&magic == b"%PDF-", "Only PDF attachments are accepted");
    Ok(tmp)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trusts_only_expected_provider_hosts_or_exact_config_entries() {
        let configured = vec!["exact.blob.core.windows.net".to_string()];
        for host in [
            "files.oaiusercontent.com",
            "sdmntprwestus3.oaiusercontent.com",
            "exact.blob.core.windows.net",
        ] {
            assert!(trusted_host(host, &configured));
        }
        for host in [
            "files.oaiusercontent.com.invalid",
            "sdmntprx.foo.oaiusercontent.com",
            "oaisdmntprwestus7.blob.core.windows.net",
            "oaiusercontent.com",
        ] {
            assert!(!trusted_host(host, &configured));
        }
        for url in [
            "http://files.oaiusercontent.com/a",
            "https://files.oaiusercontent.com@localhost/a",
            "https://files.oaiusercontent.com:8443/a",
            "https://127.0.0.1/a",
        ] {
            assert!(validate_url(&reqwest::Url::parse(url).unwrap(), &configured).is_err());
        }
    }
    #[test]
    fn rejects_nonpublic_destinations() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "169.254.169.254",
            "100.64.0.1",
            "192.168.0.1",
        ] {
            assert!(!public_v4(ip.parse().unwrap()));
        }
        assert!(public_v4("8.8.8.8".parse().unwrap()));
    }
}
