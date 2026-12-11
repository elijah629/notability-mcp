use std::{collections::HashMap, env, sync::{Arc, Mutex}, time::{Duration, Instant, SystemTime, UNIX_EPOCH}};

use anyhow::{Context, Result, ensure};
use axum::{
    Router, body::{Body, Bytes}, extract::{DefaultBodyLimit, Path, Query, Request, State}, http::{HeaderValue, StatusCode, header},
    middleware::{self, Next}, response::{IntoResponse, Response}, routing::{get, post},
};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use reqwest::{Client, Url};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use serde::Deserialize;
use serde_json::json;
use tokio_util::io::ReaderStream;

use crate::{Server, audio, config::Config, library};

#[derive(Clone)]
pub struct Access {
    pub write: bool,
}

#[derive(Default)]
pub struct Downloads(Mutex<HashMap<String, DownloadGrant>>);

#[derive(Clone)]
struct DownloadGrant {
    expires: Instant,
    id: String,
    format: String,
}

impl Downloads {
    pub fn with_links(&self, config: &Config, mut result: serde_json::Value) -> Result<serde_json::Value> {
        if !config.browser_downloads || config.public_url.is_none() { return Ok(result); }
        let id = result["id"].as_str().context("Missing export ID")?.to_owned();
        if let Some(files) = result["files"].as_array_mut() {
            for file in files {
                let format = file["format"].as_str().context("Missing export format")?.to_owned();
                let grant = self.issue(config, id.clone(), format)?;
                file["download_url"] = grant["url"].clone();
                file["expires_in"] = grant["expires_in"].clone();
            }
        }
        Ok(result)
    }

    pub fn issue(&self, config: &Config, id: String, format: String) -> Result<serde_json::Value> {
        let ttl = Duration::from_secs(if format.starts_with("generated") { config.export_retention_seconds.min(86_400) } else { 120 });
        let base = config.public_url.as_deref().filter(|_| config.browser_downloads)
            .context("Browser downloads are disabled")?;
        library::file(config, &id, &format)?;
        let mut bytes = [0; 32];
        getrandom::fill(&mut bytes).map_err(|error| anyhow::anyhow!("Generate download token: {error}"))?;
        let token = URL_SAFE_NO_PAD.encode(bytes);
        let now = Instant::now();
        let mut grants = self.0.lock().map_err(|_| anyhow::anyhow!("Download service unavailable"))?;
        grants.retain(|_, grant| grant.expires > now);
        ensure!(grants.len() < 256, "Too many active download links");
        grants.insert(token.clone(), DownloadGrant { expires: now + ttl, id, format });
        Ok(json!({"url": format!("{}/downloads/{token}", base.trim_end_matches('/')), "expires_in": ttl.as_secs()}))
    }
}

struct Auth {
    client: Client,
    settings: crate::config::OAuth,
    secret: String,
    resource: String,
    metadata: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Audience {
    One(String),
    Multiple(Vec<String>),
}

#[derive(Deserialize)]
struct Token {
    active: bool,
    sub: Option<String>,
    aud: Option<Audience>,
    iss: Option<String>,
    exp: Option<u64>,
    scope: Option<String>,
}

impl Auth {
    async fn verify(&self, token: &str) -> Result<Access> {
        let token: Token = self.client.post(&self.settings.introspection_url)
            .basic_auth(&self.settings.client_id, Some(&self.secret))
            .form(&[("token", token), ("token_type_hint", "access_token")])
            .send().await?.error_for_status()?.json().await?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        self.claims(token, now)
    }

    fn claims(&self, token: Token, now: u64) -> Result<Access> {
        let audience = match token.aud {
            Some(Audience::One(value)) => value == self.resource,
            Some(Audience::Multiple(values)) => values.iter().any(|value| value == &self.resource),
            None => false,
        };
        ensure!(token.active && audience && token.exp.is_some_and(|exp| exp > now)
            && token.iss.is_none_or(|iss| iss == self.settings.issuer)
            && token.sub.is_some_and(|subject| self.settings.subjects.contains(&subject)),
            "Token is invalid for this resource");
        let scopes = token.scope.as_deref().unwrap_or("").split_ascii_whitespace();
        ensure!(scopes.clone().any(|scope| scope == "notes:read"), "Missing notes:read scope");
        Ok(Access { write: scopes.clone().any(|scope| scope == "notes:write") })
    }
}

async fn authorized(State(auth): State<Arc<Auth>>, mut request: Request, next: Next) -> Response {
    let headers = request.headers();
    if headers.contains_key(header::ORIGIN) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let token = headers.get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok()).and_then(|value| value.split_once(' '))
        .filter(|(scheme, token)| scheme.eq_ignore_ascii_case("bearer") && !token.is_empty())
        .map(|(_, token)| token);
    if let Some(token) = token
        && let Ok(access) = auth.verify(token).await
    {
        request.headers_mut().remove(header::AUTHORIZATION);
        request.extensions_mut().insert(access);
        return next.run(request).await;
    }
    let mut response = StatusCode::UNAUTHORIZED.into_response();
    response.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_str(
        &format!("Bearer resource_metadata=\"{}\", scope=\"notes:read\"", auth.metadata),
    ).expect("validated HTTPS URL"));
    response
}

async fn download(State(config): State<Arc<Config>>, Path((encoded, format)): Path<(String, String)>) -> Response {
    let Ok(id) = URL_SAFE_NO_PAD.decode(encoded).and_then(|bytes| {
        String::from_utf8(bytes).map_err(|_| base64::DecodeError::InvalidLength(0))
    }) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    send_file(&config, &id, &format).await
}

async fn browser_download(
    State((config, downloads)): State<(Arc<Config>, Arc<Downloads>)>,
    Path(token): Path<String>,
) -> Response {
    let grant = downloads.0.lock().ok().and_then(|grants| grants.get(&token).cloned());
    match grant {
        Some(grant) if grant.expires > Instant::now() => send_file(&config, &grant.id, &grant.format).await,
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn send_file(config: &Config, id: &str, format: &str) -> Response {
    let Ok((path, mime)) = library::file(config, id, format) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(file) = tokio::fs::File::open(path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(metadata) = file.metadata().await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let filename = library::download_name(config,id,format);
    ([
        (header::CONTENT_TYPE, mime.to_owned()),
        (header::CONTENT_LENGTH, metadata.len().to_string()),
        (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{filename}\"")),
        (header::CACHE_CONTROL, "private, no-store".into()),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff".into()),
        (header::REFERRER_POLICY, "no-referrer".into()),
    ], Body::from_stream(ReaderStream::new(file))).into_response()
}

#[derive(Default, Deserialize)]
struct TranscriptionQuery {
    #[serde(flatten)]
    options: audio::Options,
}

async fn transcribe_audio(
    State(server): State<Server>,
    Query(query): Query<TranscriptionQuery>,
    req: Request,
) -> Response {
    if !req.extensions().get::<Access>().is_some_and(|access| access.write) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Some(engine) = &server.config.audio else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(_permit) = server.transcription.try_acquire() else {
        return (StatusCode::TOO_MANY_REQUESTS, "Transcription is busy; retry shortly.").into_response();
    };
    use axum::extract::FromRequest;
    let bytes = match tokio::time::timeout(Duration::from_secs(60), Bytes::from_request(req, &server)).await {
        Ok(Ok(bytes)) if !bytes.is_empty() => bytes,
        Ok(Ok(_)) => return (StatusCode::BAD_REQUEST, "Upload one audio file in the request body.").into_response(),
        Ok(Err(error)) => return error.into_response(),
        Err(_) => return StatusCode::REQUEST_TIMEOUT.into_response(),
    };
    let result = async {
        let tmp = tempfile::NamedTempFile::new()?;
        tokio::fs::write(tmp.path(), bytes).await?;
        engine.transcribe(tmp.path(), query.options).await
    }.await;
    match result {
        Ok(transcript) => ([(header::CACHE_CONTROL, "private, no-store")], axum::Json(transcript)).into_response(),
        Err(error) => {
            eprintln!("Audio transcription failed: {error:#}");
            (StatusCode::UNPROCESSABLE_ENTITY, error.to_string()).into_response()
        }
    }
}

fn https_url(input: &str) -> Result<Url> {
    let url = Url::parse(input)?;
    ensure!(url.scheme() == "https" && url.host_str().is_some()
        && url.username().is_empty() && url.password().is_none()
        && url.query().is_none() && url.fragment().is_none(), "Expected a clean HTTPS URL");
    Ok(url)
}

pub async fn serve(config: Config) -> Result<()> {
    let listen = config.listen.context("HTTP requires mcp.listen")?;
    ensure!(listen.ip().is_loopback(), "Bind HTTP to loopback behind your HTTPS reverse proxy");
    let public = https_url(config.public_url.as_deref().context("HTTP requires mcp.public_url")?)?;
    ensure!(public.path() == "/", "mcp.public_url must be a dedicated origin");
    let base = public.as_str().trim_end_matches('/');
    let resource = format!("{base}/mcp");
    let metadata = format!("{base}/.well-known/oauth-protected-resource/mcp");
    let mut config = config;
    let settings = config.oauth.take().context("HTTP requires mcp.oauth")?;
    https_url(&settings.issuer)?;
    https_url(&settings.introspection_url)?;
    ensure!(!settings.subjects.is_empty(), "Allowlist at least one OAuth subject");
    let secret = env::var(&settings.secret_env).context("Read the introspection client secret from the configured environment variable")?;
    ensure!(!secret.is_empty(), "Empty introspection client secret");
    let issuer = settings.issuer.clone();
    let auth = Arc::new(Auth {
        client: Client::builder().https_only(true).redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(8)).build()?,
        secret, settings, resource: resource.clone(), metadata,
    });
    let config = Arc::new(config);
    let downloads = Arc::new(Downloads::default());
    let handler = Server::new(config.clone(), true, downloads.clone());
    let mcp_handler = handler.clone();
    let service = StreamableHttpService::new(
        move || Ok(mcp_handler.clone()),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default()
            .with_stateful_mode(false).with_json_response(true)
            .with_allowed_hosts([public.authority().to_owned()]),
    );
    let protected = Router::new()
        .route_service("/mcp", service)
        .route("/files/{id}/{format}", get(download))
        .with_state(config.clone())
        .layer(tower_http::limit::RequestBodyLimitLayer::new(1024 * 1024));
    let protected = if config.audio.is_some() {
        protected.merge(Router::new()
            .route("/transcribe", post(transcribe_audio))
            .layer(DefaultBodyLimit::max(crate::upload::LIMIT))
            .with_state(handler))
    } else { protected };
    let protected = protected.route_layer(middleware::from_fn_with_state(auth, authorized));
    let key = json!({
        "resource": resource,
        "authorization_servers": [issuer],
        "scopes_supported": ["notes:read", "notes:write"],
        "bearer_methods_supported": ["header"],
    });
    let router = protected
        .route("/.well-known/oauth-protected-resource/mcp", get(move || {
            let key = key.clone();
            async move { axum::Json(key) }
        }))
        .merge(Router::new().route("/downloads/{token}", get(browser_download))
            .with_state((config, downloads)));
    let listener = tokio::net::TcpListener::bind(listen).await?;
    axum::serve(listener, router)
        .with_graceful_shutdown(async { let _ = tokio::signal::ctrl_c().await; }).await?;
    Ok(())
}

#[cfg(test)]
mod transcription_tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    #[ignore = "requires FFmpeg, the local MLX runtime, and a synthetic spoken fixture"]
    async fn direct_api_transcribes_real_audio() {
        let fixture = std::env::var("NOTABILITY_TEST_AUDIO").unwrap();
        let setting = |name| serde_json::to_string(&std::env::var(name).unwrap()).unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let config_file = scratch.path().join("notability-mcp.toml");
        std::fs::write(&config_file, format!(
            "[transcription]\ncohere_model = {}\nqwen_model = {}\npython = {}\nworker = {}\nffmpeg = {}\n",
            setting("NOTABILITY_TEST_MODEL"), setting("NOTABILITY_TEST_QWEN"),
            setting("NOTABILITY_TEST_PYTHON"), setting("NOTABILITY_TEST_WORKER"), setting("NOTABILITY_TEST_FFMPEG")
        )).unwrap();
        let config = Arc::new(Config::read(&config_file).unwrap());
        let server = Server::new(config, true, Arc::new(Downloads::default()));
        let request = |write: bool, body: Body| Request::builder()
            .extension(Access { write }).body(body).unwrap();
        assert_eq!(transcribe_audio(State(server.clone()), Query(TranscriptionQuery::default()), request(false, Body::empty())).await.status(),
            StatusCode::FORBIDDEN);
        assert_eq!(transcribe_audio(State(server.clone()), Query(TranscriptionQuery::default()), request(true, Body::empty())).await.status(),
            StatusCode::BAD_REQUEST);
        let response = transcribe_audio(State(server.clone()), Query(TranscriptionQuery { options: audio::Options { backend: Some(notability_transcription::Backend::Cohere), language: Some("en".into()), ..Default::default() } }), request(true, Body::from(std::fs::read(&fixture).unwrap()))).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CACHE_CONTROL], "private, no-store");
        let bytes = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(result["language"], "en");
        assert!(result["text"].as_str().unwrap().to_lowercase().contains("cascade pivot"), "{result}");
        assert!(result["segments"][0]["end_ms"].as_u64().unwrap() > 0);
        let response = transcribe_audio(State(server), Query(TranscriptionQuery {
            options: audio::Options { backend: Some(notability_transcription::Backend::Qwen), ..Default::default() },
        }), request(true, Body::from(std::fs::read(&fixture).unwrap()))).await;
        assert_eq!(response.status(), StatusCode::OK);
        let qwen: serde_json::Value = serde_json::from_slice(&to_bytes(response.into_body(), 64 * 1024).await.unwrap()).unwrap();
        assert_eq!(qwen["engine"], "qwen3-asr-1.7b");
        assert!(qwen["text"].as_str().unwrap().to_lowercase().contains("cascade pivot"), "{qwen}");
        if let Ok(path) = std::env::var("NOTABILITY_TEST_LONG_AUDIO") {
            let long = Server::new(Arc::new(Config::read(&config_file).unwrap()), true, Arc::new(Downloads::default()));
            let options = audio::Options {
                backend: Some(notability_transcription::Backend::Cohere), language: Some("en".into()),
                diarize: Some(true),
            };
            let response = transcribe_audio(State(long), Query(TranscriptionQuery { options }), request(true, Body::from(std::fs::read(path).unwrap()))).await;
            assert_eq!(response.status(), StatusCode::OK);
            let result: serde_json::Value = serde_json::from_slice(&to_bytes(response.into_body(), 128 * 1024).await.unwrap()).unwrap();
            assert!(result["duration_ms"].as_u64().unwrap() > 3_600_000);
            let segments = result["segments"].as_array().unwrap();
            assert!(segments.iter().any(|segment| segment["start_ms"].as_u64().unwrap() > 3_600_000 &&
                segment["text"].as_str().unwrap().to_lowercase().contains("cascade pivot")
                && segment["speaker"] == "right_channel"), "{result}");
        }
    }
}
