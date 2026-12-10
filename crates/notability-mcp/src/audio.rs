use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

pub const MAX_UPLOAD: usize = 64 * 1024 * 1024;
const MAX_PCM_BYTES: u64 = 15 * 60 * 16_000 * 2;

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    #[default]
    Whisper,
    Parakeet,
}

pub struct Engine {
    pub ffmpeg: PathBuf,
    pub whisper: PathBuf,
    pub model: PathBuf,
    pub use_gpu: bool,
    pub default_backend: Backend,
    pub parakeet: Option<PathBuf>,
    pub parakeet_models: PathBuf,
}

#[derive(Deserialize)]
struct ModelOutput {
    result: Option<ModelResult>,
    transcription: Vec<ModelSegment>,
}

#[derive(Deserialize)]
struct ModelResult {
    language: Option<String>,
}

#[derive(Deserialize)]
struct ModelSegment {
    offsets: Offsets,
    text: String,
}

#[derive(Deserialize)]
struct Offsets {
    from: u64,
    to: u64,
}

#[derive(Serialize)]
pub struct Transcript {
    engine: &'static str,
    language: Option<String>,
    text: String,
    segments: Vec<Segment>,
}

#[derive(Serialize)]
struct Segment {
    start_ms: u64,
    end_ms: u64,
    text: String,
}

impl Transcript {
    fn parse(bytes: &[u8], engine: &'static str) -> Result<Self> {
        let input: ModelOutput =
            serde_json::from_slice(bytes).context("Invalid transcription output")?;
        let mut segments = Vec::with_capacity(input.transcription.len());
        for model in input.transcription {
            ensure!(
                model.offsets.from <= model.offsets.to,
                "Invalid transcription timestamps"
            );
            let text = model.text.trim();
            if !text.is_empty() {
                segments.push(Segment {
                    start_ms: model.offsets.from,
                    end_ms: model.offsets.to,
                    text: text.to_owned(),
                });
            }
        }
        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Self {
            engine,
            language: input.result.and_then(|r| r.language),
            text,
            segments,
        })
    }
}

async fn run(cmd: &mut Command, name: &str, seconds: u64) -> Result<()> {
    let mut child = cmd
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Could not start {name}"))?;
    let status = match tokio::time::timeout(Duration::from_secs(seconds), child.wait()).await {
        Ok(status) => status?,
        Err(_) => {
            let _ = child.kill().await;
            anyhow::bail!("{name} timed out");
        }
    };
    ensure!(status.success(), "{name} could not process the audio");
    Ok(())
}

impl Engine {
    pub async fn transcribe(&self, source: &Path, backend: Option<Backend>) -> Result<Transcript> {
        let backend = backend.unwrap_or(self.default_backend);
        let scratch = tempfile::tempdir()?;
        let wav = scratch.path().join("input.wav");
        let prefix = scratch.path().join("transcript");
        let output = prefix.with_extension("json");
        // Decode one second beyond the limit so long input is rejected, not silently truncated.
        run(
            Command::new(&self.ffmpeg)
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-format_whitelist",
                    "aac,aiff,flac,matroska,webm,mov,mp3,ogg,wav",
                    "-i",
                ])
                .arg(source)
                .args([
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-t",
                    "901",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    "-bitexact",
                    "-f",
                    "wav",
                ])
                .arg(&wav),
            "FFmpeg",
            45,
        )
        .await?;
        // FFmpeg's bit-exact mono PCM WAV has a fixed 44-byte header.
        let pcm_bytes = tokio::fs::metadata(&wav).await?.len().saturating_sub(44);
        ensure!(pcm_bytes > 0, "Audio contains no samples");
        ensure!(pcm_bytes <= MAX_PCM_BYTES, "Audio exceeds 15 minutes");
        let engine = match backend {
            Backend::Whisper => {
                ensure!(
                    self.model.is_file(),
                    "The configured Whisper model file is not available"
                );
                let mut whisper = Command::new(&self.whisper);
                whisper
                    .arg("-m")
                    .arg(&self.model)
                    .arg("-f")
                    .arg(&wav)
                    .args(["-l", "auto", "-oj", "-np", "-of"])
                    .arg(&prefix)
                    .env("TMPDIR", scratch.path());
                if !self.use_gpu {
                    whisper.arg("-ng");
                }
                run(&mut whisper, "Whisper", 180).await?;
                "whisper.cpp"
            }
            Backend::Parakeet => {
                let cli = self
                    .parakeet
                    .as_ref()
                    .context("Parakeet is not configured on this server")?;
                let models = self.parakeet_models.join("parakeet");
                ensure!(
                    std::fs::read_dir(&models)
                        .ok()
                        .and_then(|mut dirs| dirs.next())
                        .is_some(),
                    "Parakeet models are not prepared on this server; use Whisper for now"
                );
                run(
                    Command::new(cli)
                        .arg(&wav)
                        .arg(&output)
                        .env("NOTABILITY_MODELS_DIR", &self.parakeet_models)
                        .env_remove("NOTABILITY_VOCABULARY_FILE")
                        .env_remove("NOTABILITY_VOCABULARY_CONTEXTS")
                        .env_remove("NOTABILITY_VOCABULARY_CONTEXT")
                        .env("TMPDIR", scratch.path()),
                    "Parakeet TDT v3",
                    180,
                )
                .await?;
                "parakeet-tdt-v3"
            }
        };
        ensure!(
            tokio::fs::metadata(&output).await?.len() <= 4 * 1024 * 1024,
            "Transcript output is too large"
        );
        Transcript::parse(&tokio::fs::read(output).await?, engine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combines_timestamped_text_and_ignores_empty_segments() {
        let t = Transcript::parse(br#"{"transcription":[{"offsets":{"from":200,"to":900},"text":"Hello."},{"offsets":{"from":901,"to":920},"text":" "},{"offsets":{"from":1000,"to":1100},"text":"Hola."}]}"#, "whisper.cpp").unwrap();
        assert_eq!(t.text, "Hello. Hola.");
        assert_eq!(t.segments.len(), 2);
        assert_eq!(t.segments[1].start_ms, 1000);
        assert_eq!(t.segments[1].end_ms, 1100);
    }

    #[test]
    fn rejects_backwards_timestamps() {
        assert!(
            Transcript::parse(
                br#"{"transcription":[{"offsets":{"from":2,"to":1},"text":"test"}]}"#,
                "parakeet-tdt-v3"
            )
            .is_err()
        );
    }
}
