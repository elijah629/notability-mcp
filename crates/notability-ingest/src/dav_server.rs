use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, mpsc::SyncSender},
    time::Duration,
};

use anyhow::{Context, Result};
use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderValue, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use dav_server::{DavHandler, localfs::LocalFs, memls::MemLs};
use http_body_util::Limited;
use percent_encoding::percent_decode_str;
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Semaphore};

use crate::{config::Config, folders::Folders};

struct Share {
    raw: PathBuf,
    backup: DavHandler,
    backup_login: Vec<u8>,
    slots: Semaphore,
    max_size: usize,
    wake: SyncSender<()>,
}

pub fn router(
    config: &Config,
    folders: &Folders,
    password: Vec<u8>,
    wake: SyncSender<()>,
) -> Result<Router> {
    // Canonicalize the parent (for example, macOS /var) without accepting
    // a symlink at either of the two configured directory names.
    let expected = |path: PathBuf| -> Result<PathBuf> {
        let parent = path.parent().context("Missing configured folder parent")?;
        let name = path.file_name().context("Missing configured folder name")?;
        Ok(parent.canonicalize()?.join(name))
    };
    anyhow::ensure!(
        folders.source == expected(config.source_dir())?
            && folders.processed == expected(config.processed_dir())?,
        "Source and processed must be real folders at their configured paths"
    );
    let raw = folders.source.clone();
    let backup = DavHandler::builder()
        .filesystem(LocalFs::new(&raw, false, false, false))
        .locksystem(MemLs::new())
        .build_handler();
    let mut backup_login = format!("{}:", config.backup_user).into_bytes();
    backup_login.extend(password);
    let data = Arc::new(Share {
        raw,
        backup,
        backup_login,
        slots: Semaphore::new(16),
        max_size: config.size_limit() as usize,
        wake,
    });
    Ok(Router::new().fallback(request).with_state(data))
}

pub async fn serve(listener: TcpListener, router: Router) -> Result<()> {
    axum::serve(listener, router)
        .await
        .context("Serve Notability WebDAV")
}

async fn request(State(share): State<Arc<Share>>, req: Request) -> Response {
    let method = req.method().as_str();
    let path = req.uri().path();
    if retired_path(path) {
        return StatusCode::NOT_FOUND.into_response();
    }
    if !authenticated(
        req.headers().get(header::AUTHORIZATION),
        &share.backup_login,
    ) {
        return (
            StatusCode::UNAUTHORIZED,
            [(
                header::WWW_AUTHENTICATE,
                "Basic realm=\"Notability Agentic Sync\", charset=\"UTF-8\"",
            )],
        )
            .into_response();
    }

    let reading = matches!(method, "OPTIONS" | "GET" | "HEAD" | "PROPFIND");
    if !matches!(
        method,
        "OPTIONS"
            | "GET"
            | "HEAD"
            | "PROPFIND"
            | "PROPPATCH"
            | "PUT"
            | "MKCOL"
            | "MOVE"
            | "DELETE"
            | "LOCK"
            | "UNLOCK"
    ) {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    if method == "PROPFIND"
        && req
            .headers()
            .get("depth")
            .is_none_or(|value| value != "0" && value != "1")
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Ok(_slot) = share.slots.try_acquire() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    if !check_path(&share.raw, path)
        || !reading && path.trim_matches('/').is_empty() && method != "PROPPATCH"
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    if method == "MOVE" {
        let destination = req
            .headers()
            .get("destination")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<Uri>().ok());
        if destination.as_ref().is_none_or(|uri| {
            uri.path().trim_matches('/').is_empty()
                || retired_path(uri.path())
                || uri.query().is_some()
                || !check_path(&share.raw, uri.path())
        }) {
            return StatusCode::FORBIDDEN.into_response();
        }
    }
    let limit = if method == "PUT" {
        share.max_size
    } else {
        1024 * 1024
    };
    if req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|size| size.to_str().ok())
        .and_then(|size| size.parse::<usize>().ok())
        .is_some_and(|size| size > limit)
    {
        return StatusCode::PAYLOAD_TOO_LARGE.into_response();
    }
    let modified = matches!(method, "PUT" | "MKCOL" | "MOVE" | "DELETE");
    let req = req.map(|body| Body::new(Limited::new(body, limit)));
    match tokio::time::timeout(Duration::from_secs(1800), share.backup.handle(req)).await {
        Ok(response) => {
            if modified && response.status().is_success() {
                let _ = share.wake.try_send(());
            }
            response.map(Body::new)
        }
        Err(_) => StatusCode::REQUEST_TIMEOUT.into_response(),
    }
}

fn retired_path(path: &str) -> bool {
    path == "/library" || path.starts_with("/library/")
}

fn authenticated(header: Option<&HeaderValue>, expected: &[u8]) -> bool {
    let Some((scheme, encoded)) = header
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split_once(' '))
    else {
        return false;
    };
    scheme.eq_ignore_ascii_case("basic")
        && encoded.len() < 256
        && STANDARD
            .decode(encoded)
            .is_ok_and(|value| bool::from(value.ct_eq(expected)))
}

fn check_path(base: &Path, path: &str) -> bool {
    let mut current = base.to_owned();
    for part in path.trim_matches('/').split('/').filter(|p| !p.is_empty()) {
        let Ok(part) = percent_decode_str(part).decode_utf8() else {
            return false;
        };
        if matches!(part.as_ref(), "." | "..") || part.contains(['/', '\\', '\0']) {
            return false;
        }
        current.push(part.as_ref());
        match fs::symlink_metadata(&current) {
            Ok(meta) if !meta.is_symlink() && (meta.is_dir() || meta.is_file()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            _ => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;
    use tower::ServiceExt;

    #[tokio::test]
    async fn public_webdav_exposes_only_the_authenticated_backup_folder() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("notes");
        let raw = root.join("notability");
        fs::create_dir_all(&raw).unwrap();
        let state = temp.path().join("state");
        let config = Config::new(
            root.clone(),
            state.clone(),
            crate::config::listen(),
            "writer".into(),
        );
        let folders = Folders::open(&raw, &root.join("processed"), &state).unwrap();
        let (wake, pending) = std::sync::mpsc::sync_channel(1);
        let app = router(&config, &folders, b"write-key".to_vec(), wake).unwrap();
        let writer = format!("Basic {}", STANDARD.encode("writer:write-key"));
        let call = |method: &'static str, path: &'static str, auth: String| {
            let app = app.clone();
            async move {
                let request = Request::builder()
                    .method(method)
                    .uri(path)
                    .header("authorization", auth)
                    .header("depth", "0")
                    .body(if method == "PUT" {
                        Body::from("test backup")
                    } else {
                        Body::empty()
                    })
                    .unwrap();
                app.oneshot(request).await.unwrap().status()
            }
        };
        assert_eq!(
            call("PROPFIND", "/", String::new()).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            call("PUT", "/fixture.note", writer.clone()).await,
            StatusCode::CREATED
        );
        assert!(pending.try_recv().is_ok());
        assert_eq!(fs::read(raw.join("fixture.note")).unwrap(), b"test backup");
        fs::write(folders.processed.join("index.md"), b"private library").unwrap();
        assert_eq!(
            call("GET", "/library/Processed/index.md", writer.clone()).await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call("GET", "/Processed/index.md", writer.clone()).await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call("PROPFIND", "/library/", String::new()).await,
            StatusCode::NOT_FOUND
        );
        let target = temp.path().join("outside");
        fs::write(&target, b"outside").unwrap();
        std::os::unix::fs::symlink(target, raw.join("link")).unwrap();
        assert_eq!(call("GET", "/link", writer).await, StatusCode::FORBIDDEN);
    }
}
