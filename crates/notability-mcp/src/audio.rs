use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::{io::AsyncReadExt, process::Command};

pub const MAX_UPLOAD: usize = 64 * 1024 * 1024;
const SAMPLE_RATE: usize = 16_000;
const CHUNK_SECONDS: usize = 54;
const OVERLAP_SECONDS: usize = 3;

#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
pub struct Options {
    /// Select whisper or parakeet. If omitted, use the server default.
    pub backend: Option<Backend>,
    /// Spoken language code (for example "es"); "auto" is the default. Overrides use Whisper.
    pub language: Option<String>,
    /// Whisper only: reuse previous decoded text within a chunk. Set false to reduce repetition.
    pub condition_on_previous_text: Option<bool>,
    /// Label speakers on channel-separated stereo recordings. Mixed or mono speech is not labeled.
    pub diarize: Option<bool>,
}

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
    languages: Vec<String>,
    duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker_label_method: Option<&'static str>,
}

#[derive(Serialize)]
struct Segment {
    start_ms: u64,
    end_ms: u64,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker: Option<&'static str>,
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
                    speaker: None,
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
            languages: Vec::new(),
            duration_ms: 0,
            speaker_label_method: None,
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

fn wav_bytes(pcm: &[u8], channels: u16) -> Vec<u8> {
    let size = pcm.len() as u32;
    let align = channels * 2;
    let mut wav = Vec::with_capacity(pcm.len() + 44);
    wav.extend(b"RIFF");
    wav.extend((size + 36).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(channels.to_le_bytes());
    wav.extend((SAMPLE_RATE as u32).to_le_bytes());
    wav.extend((SAMPLE_RATE as u32 * u32::from(align)).to_le_bytes());
    wav.extend(align.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(size.to_le_bytes());
    wav.extend(pcm);
    wav
}

fn channel_speaker(stereo: &[u8], start_ms: u64, end_ms: u64) -> Option<&'static str> {
    let start = (start_ms as usize * 16 * 4).min(stereo.len());
    let end = (end_ms as usize * 16 * 4).min(stereo.len());
    let (mut left, mut right) = (0u64, 0u64);
    for frame in stereo[start..end].chunks_exact(4) {
        let l = i64::from(i16::from_le_bytes([frame[0], frame[1]]));
        let r = i64::from(i16::from_le_bytes([frame[2], frame[3]]));
        left += (l * l) as u64;
        right += (r * r) as u64;
    }
    if left > right.saturating_mul(8) {
        Some("left_channel")
    } else if right > left.saturating_mul(8) {
        Some("right_channel")
    } else {
        None
    }
}

fn language_code(language: Option<&str>) -> Result<String> {
    let code = language.unwrap_or("auto").trim().to_ascii_lowercase();
    ensure!(
        code == "auto"
            || ((2..=3).contains(&code.len()) && code.bytes().all(|b| b.is_ascii_lowercase())),
        "Use auto or a two- or three-letter language code"
    );
    Ok(code)
}

impl Engine {
    pub async fn transcribe(&self, source: &Path, options: Options) -> Result<Transcript> {
        let language = language_code(options.language.as_deref())?;
        let needs_whisper = language != "auto" || options.condition_on_previous_text.is_some();
        let backend = options.backend.unwrap_or(if needs_whisper {
            Backend::Whisper
        } else {
            self.default_backend
        });
        ensure!(
            !matches!(backend, Backend::Parakeet) || !needs_whisper,
            "Parakeet detects language automatically; language overrides and previous-text controls require Whisper"
        );
        let engine = match backend {
            Backend::Whisper => "whisper.cpp",
            Backend::Parakeet => "parakeet-tdt-v3",
        };
        let scratch = tempfile::tempdir()?;
        let wav = scratch.path().join("input.wav");
        let prefix = scratch.path().join("transcript");
        let output = prefix.with_extension("json");
        let diarize = options.diarize.unwrap_or(false);
        let frame_bytes = if diarize { 4 } else { 2 };
        let mut decoder = Command::new(&self.ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-xerror",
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
                "-ar",
                "16000",
                "-ac",
                if diarize { "2" } else { "1" },
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "pipe:1",
            ])
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("Could not start FFmpeg")?;
        let mut stream = decoder
            .stdout
            .take()
            .context("Could not open FFmpeg audio output")?;
        let mut pcm = vec![0u8; (CHUNK_SECONDS + 2 * OVERLAP_SECONDS) * SAMPLE_RATE * frame_bytes];
        let overlap_bytes = OVERLAP_SECONDS * SAMPLE_RATE * frame_bytes;
        let step_bytes = CHUNK_SECONDS * SAMPLE_RATE * frame_bytes;
        let mut saved_bytes = 0;
        let mut base_ms = 0;
        let mut segments: Vec<Segment> = Vec::new();
        let mut languages = std::collections::BTreeSet::new();
        let duration_ms = loop {
            let mut len = saved_bytes;
            while len < pcm.len() {
                let read =
                    tokio::time::timeout(Duration::from_secs(60), stream.read(&mut pcm[len..]))
                        .await
                        .context("FFmpeg stopped producing audio")??;
                if read == 0 {
                    break;
                }
                len += read;
            }
            ensure!(len % frame_bytes == 0, "Incomplete audio sample");
            let span_ms = (len / frame_bytes / 16) as u64;
            let final_chunk = len < pcm.len();
            if len > 0 && pcm[..len].iter().any(|&byte| byte != 0) {
                let mono = if diarize {
                    pcm[..len]
                        .chunks_exact(4)
                        .flat_map(|f| {
                            let l = i32::from(i16::from_le_bytes([f[0], f[1]]));
                            let r = i32::from(i16::from_le_bytes([f[2], f[3]]));
                            (((l + r) / 2) as i16).to_le_bytes()
                        })
                        .collect::<Vec<_>>()
                } else {
                    pcm[..len].to_vec()
                };
                tokio::fs::write(&wav, wav_bytes(&mono, 1)).await?;
                let _ = tokio::fs::remove_file(&output).await;
                match backend {
                    Backend::Whisper => {
                        ensure!(
                            self.model.is_file(),
                            "The configured Whisper model file is not available"
                        );
                        let mut cmd = Command::new(&self.whisper);
                        cmd.arg("-m")
                            .arg(&self.model)
                            .arg("-f")
                            .arg(&wav)
                            .arg("-l")
                            .arg(&language)
                            .args(["-oj", "-np", "-of"])
                            .arg(&prefix)
                            .env("TMPDIR", scratch.path());
                        if !self.use_gpu {
                            cmd.arg("-ng");
                        }
                        if options.condition_on_previous_text == Some(false) {
                            cmd.args(["-mc", "0"]);
                        }
                        run(&mut cmd, "Whisper", 180).await?;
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
                    }
                }
                let chunk = Transcript::parse(&tokio::fs::read(&output).await?, engine)?;
                if !chunk.segments.is_empty() {
                    if let Some(lang) = chunk.language {
                        languages.insert(lang);
                    }
                }
                merge(
                    &mut segments,
                    chunk.segments,
                    &pcm[..len],
                    base_ms,
                    span_ms,
                    final_chunk,
                    diarize,
                );
            }
            if final_chunk {
                break base_ms + span_ms;
            }
            pcm.copy_within(step_bytes.., 0);
            saved_bytes = 2 * overlap_bytes;
            base_ms += CHUNK_SECONDS as u64 * 1000;
        };
        ensure!(
            decoder.wait().await?.success(),
            "FFmpeg could not decode the complete audio"
        );
        ensure!(duration_ms > 0, "Audio contains no samples");
        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let languages: Vec<_> = languages.into_iter().collect();
        Ok(Transcript {
            engine,
            language: (languages.len() == 1).then(|| languages[0].clone()),
            languages,
            text,
            segments,
            duration_ms,
            speaker_label_method: diarize.then_some("stereo_channel_dominance"),
        })
    }
}

fn merge(
    output: &mut Vec<Segment>,
    chunk: Vec<Segment>,
    pcm: &[u8],
    base_ms: u64,
    span_ms: u64,
    final_chunk: bool,
    diarize: bool,
) {
    let overlap_ms = OVERLAP_SECONDS as u64 * 1000;
    for mut s in chunk {
        s.end_ms = s.end_ms.min(span_ms);
        s.start_ms = s.start_ms.min(s.end_ms);
        let mid = s.start_ms + (s.end_ms - s.start_ms) / 2;
        if (base_ms > 0 && mid < overlap_ms) || (!final_chunk && mid >= span_ms - overlap_ms) {
            continue;
        }
        if diarize {
            s.speaker = channel_speaker(pcm, s.start_ms, s.end_ms);
        }
        s.start_ms += base_ms;
        s.end_ms += base_ms;
        // If both models' windows retained the same boundary words, remove just
        // the exact duplicate prefix. Never drop distinct text based on overlap alone.
        if let Some(last) = output.last() {
            if s.start_ms < last.end_ms
                && s.start_ms >= base_ms
                && base_ms > 0
                && s.start_ms - base_ms < 2 * overlap_ms
            {
                let a: Vec<_> = last.text.split_whitespace().collect();
                let b: Vec<_> = s.text.split_whitespace().collect();
                let n = (1..=a.len().min(b.len()))
                    .rev()
                    .find(|&n| a[a.len() - n..] == b[..n])
                    .unwrap_or(0);
                if n == b.len() {
                    continue;
                }
                if n > 0 {
                    s.text = b[n..].join(" ");
                }
            }
            s.start_ms = s.start_ms.max(last.start_ms);
            s.end_ms = s.end_ms.max(s.start_ms);
        }
        output.push(s);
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
    fn labels_only_dominant_stereo_channels() {
        let pcm = [0xff, 0x7f, 0, 0, 0, 0, 0xff, 0x7f];
        assert_eq!(channel_speaker(&pcm[..4], 0, 1), Some("left_channel"));
        assert_eq!(channel_speaker(&pcm[4..], 0, 1), Some("right_channel"));
        assert_eq!(channel_speaker(&pcm, 0, 1), None);
        assert_eq!(channel_speaker(&[1, 0, 1, 0], 0, 1), None);
    }

    #[test]
    fn preserves_tail_and_rebases_the_next_chunk() {
        let t = Transcript::parse(br#"{"transcription":[{"offsets":{"from":1000,"to":2000},"text":"duplicate"},{"offsets":{"from":6000,"to":7000},"text":"final words"}]}"#, "parakeet-tdt-v3").unwrap();
        let mut out = Vec::new();
        merge(&mut out, t.segments, &[], 3_600_000, 7000, true, false);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].start_ms, 3_606_000);
        assert_eq!(out[0].text, "final words");
    }

    #[test]
    fn validates_language_overrides() {
        assert_eq!(language_code(Some(" ES ")).unwrap(), "es");
        assert_eq!(language_code(None).unwrap(), "auto");
        assert!(language_code(Some("--prompt")).is_err());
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
