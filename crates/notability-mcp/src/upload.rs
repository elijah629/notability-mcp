//! Fetch client-provided attachments only from administrator-approved HTTPS hosts.
use std::{io::Write, net::{IpAddr, Ipv4Addr}, time::Duration};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use crate::config::Config;

const LIMIT: usize = 64 * 1024 * 1024;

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
    let [a,b,c,_] = ip.octets();
    !ip.is_private() && !ip.is_loopback() && !ip.is_link_local()
        && !ip.is_multicast() && !ip.is_broadcast() && !ip.is_unspecified()
        && a != 0 && a < 224 && !(a == 100 && (64..=127).contains(&b))
        && !(a == 192 && (b == 0 || (b == 88 && c == 99)))
        && !(a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100)))
        && !(a == 203 && b == 0 && c == 113)
}

pub async fn fetch(config: &Config, file: Attachment) -> Result<tempfile::NamedTempFile> {
    let url = reqwest::Url::parse(&file.download_url).context("Invalid attachment URL")?;
    let host = url.domain().context("Attachment must use a DNS hostname")?.to_owned();
    ensure!(url.scheme() == "https" && url.port_or_known_default() == Some(443)
        && url.username().is_empty() && url.password().is_none()
        && url.fragment().is_none(), "Expected HTTPS attachment URL");
    ensure!(config.upload_hosts.iter().any(|h| h.eq_ignore_ascii_case(&host)),
        "Attachment host is not configured in mcp.upload_hosts");
    let addresses: Vec<_> = tokio::time::timeout(Duration::from_secs(10), tokio::net::lookup_host((host.as_str(),443))).await??
        .collect();
    ensure!(!addresses.is_empty() && addresses.iter().all(|a| match a.ip() {
        IpAddr::V4(ip) => public_v4(ip),
        IpAddr::V6(_) => true,
    }), "Attachment host resolves to a prohibited address");
    let address = addresses.into_iter().find(|a| matches!(a.ip(),IpAddr::V4(ip) if public_v4(ip)))
        .context("Attachment host needs a public IPv4 address")?;
    let client = reqwest::Client::builder().https_only(true).no_proxy()
        .redirect(reqwest::redirect::Policy::none()).resolve(&host,address)
        .timeout(Duration::from_secs(90)).build()?;
    let mut response = client.get(url).send().await.map_err(|_| anyhow::anyhow!("Attachment download failed"))?
        .error_for_status().map_err(|_| anyhow::anyhow!("Attachment download was rejected"))?;
    ensure!(response.content_length().is_none_or(|n| n <= LIMIT as u64), "Attachment exceeds 64 MiB");
    let mut tmp = tempfile::NamedTempFile::new_in(&config.output)?;
    let mut total = 0usize;
    while let Some(chunk) = response.chunk().await.map_err(|_| anyhow::anyhow!("Attachment download interrupted"))? {
        total = total.checked_add(chunk.len()).context("Attachment too large")?;
        ensure!(total <= LIMIT, "Attachment exceeds 64 MiB");
        tmp.write_all(&chunk)?;
    }
    tmp.flush()?;
    Ok(tmp)
}

pub async fn pdf(config: &Config, file: Attachment) -> Result<tempfile::NamedTempFile> {
    let mut tmp = fetch(config, file).await?;
    use std::io::{Read, Seek};
    let mut magic = [0;5];
    tmp.as_file_mut().rewind()?;
    tmp.as_file_mut().read_exact(&mut magic)?;
    ensure!(&magic == b"%PDF-", "Only PDF attachments are accepted");
    Ok(tmp)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_nonpublic_destinations() {
        for ip in ["127.0.0.1","10.1.2.3","169.254.169.254","100.64.0.1","192.168.0.1"] {
            assert!(!public_v4(ip.parse().unwrap()));
        }
        assert!(public_v4("8.8.8.8".parse().unwrap()));
    }
}
