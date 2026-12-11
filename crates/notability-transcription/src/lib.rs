use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};

const SAMPLE_RATE: usize = 16_000;
const WINDOW_SECONDS: usize = 30;
const COHERE_OVERLAP_SECONDS: usize = 3;

#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
pub struct Options {
    /// Cohere (default) or Qwen3-ASR.
    pub backend: Option<Backend>,
    /// Spoken language code (e.g. "es") or "auto".
    pub language: Option<String>,
    /// Label separate stereo channels; this does not identify speakers in mixed audio.
    pub diarize: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    #[default]
    Cohere,
    Qwen,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub ffmpeg: Option<PathBuf>,
    pub python: PathBuf,
    pub worker: PathBuf,
    pub cohere_model: PathBuf,
    pub qwen_model: Option<PathBuf>,
    #[serde(default)]
    pub default_backend: Backend,
}

#[derive(Clone, Debug)]
pub struct Engine {
    settings: Settings,
    lock: PathBuf,
}

impl Settings {
    pub fn resolve(mut self, base: &Path, state: &Path) -> Engine {
        let resolve_command = |path: PathBuf| {
            if path.components().count() == 1 {
                path
            } else {
                base.join(path)
            }
        };
        self.ffmpeg = Some(resolve_command(
            self.ffmpeg.unwrap_or_else(|| "ffmpeg".into()),
        ));
        self.python = resolve_command(self.python);
        self.worker = base.join(self.worker);
        self.cohere_model = base.join(self.cohere_model);
        self.qwen_model = self.qwen_model.map(|p| base.join(p));
        Engine {
            settings: self,
            lock: state.join("transcription.lock"),
        }
    }
}

impl Engine {
    fn model(&self, backend: Backend) -> Result<&Path> {
        let path = match backend {
            Backend::Cohere => &self.settings.cohere_model,
            Backend::Qwen => self
                .settings
                .qwen_model
                .as_ref()
                .context("Qwen is not configured")?,
        };
        ensure!(
            path.join("config.json").is_file() && path.join("model.safetensors").is_file(),
            "The selected transcription model is not installed"
        );
        Ok(path)
    }

    pub fn cache_identity(&self) -> Result<String> {
        use std::time::UNIX_EPOCH;
        let model = self.model(self.settings.default_backend)?.canonicalize()?;
        let describe = |p: &Path| -> Result<String> {
            let metadata = p.metadata()?;
            Ok(format!(
                "{}:{}:{}",
                p.display(),
                metadata.len(),
                metadata.modified()?.duration_since(UNIX_EPOCH)?.as_nanos()
            ))
        };
        Ok(format!(
            "mlx-audio-v1:{:?}:{}:{}",
            self.settings.default_backend,
            describe(&model.join("model.safetensors"))?,
            describe(&self.settings.worker)?
        ))
    }

    pub fn doctor(&self) -> Result<()> {
        for backend in [Backend::Cohere, Backend::Qwen] {
            if backend != Backend::Qwen
                || self.settings.qwen_model.is_some()
                || self.settings.default_backend == backend
            {
                self.model(backend)?;
            }
        }
        ensure!(self.settings.worker.is_file(), "Missing MLX worker");
        for (command, arg) in [
            (&self.settings.python, "--version"),
            (self.settings.ffmpeg.as_ref().unwrap(), "-version"),
        ] {
            let result = std::process::Command::new(command).arg(arg).output()?;
            ensure!(
                result.status.success(),
                "Local transcription tool failed its version check"
            );
        }
        Ok(())
    }
}

struct Worker {
    _child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Worker {
    fn start(engine: &Engine, backend: Backend, language: &str, scratch: &Path) -> Result<Self> {
        let mut child = Command::new(&engine.settings.python)
            .arg("-u")
            .arg(&engine.settings.worker)
            .arg(match backend {
                Backend::Cohere => "cohere",
                Backend::Qwen => "qwen",
            })
            .arg(engine.model(backend)?)
            .arg(language)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("TMPDIR", scratch)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("Could not start the local MLX worker")?;
        let input = child.stdin.take().context("Could not open MLX input")?;
        let output = BufReader::new(child.stdout.take().context("Could not open MLX output")?);
        Ok(Self {
            _child: child,
            input,
            output,
        })
    }

    async fn transcribe(&mut self, wav: &Path, engine: &'static str) -> Result<Transcript> {
        let mut request = serde_json::to_vec(wav)?;
        request.push(b'\n');
        self.input.write_all(&request).await?;
        let mut response = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(300),
            self.output.read_until(b'\n', &mut response),
        )
        .await
        .context("Local MLX window timed out")??;
        ensure!(
            !response.is_empty(),
            "Local MLX worker stopped before returning a transcript"
        );
        if let Ok(error) = serde_json::from_slice::<WorkerError>(&response) {
            anyhow::bail!("Local MLX worker: {}", error.error);
        }
        Transcript::parse(&response, engine)
    }
}

#[derive(Deserialize)]
struct WorkerError {
    error: String,
}

async fn acquire(path: &Path) -> Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .context("Open the shared transcription lock")?;
    loop {
        match fs2::FileExt::try_lock_exclusive(&file) {
            Ok(()) => return Ok(file),
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock
                    || error.raw_os_error() == fs2::lock_contended_error().raw_os_error() =>
            {
                tokio::time::sleep(Duration::from_millis(500)).await
            }
            Err(error) => return Err(error).context("Acquire the shared transcription lock"),
        }
    }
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
    #[serde(default)]
    language: Option<String>,
}

#[derive(Deserialize)]
struct Offsets {
    from: u64,
    to: u64,
}

#[derive(Serialize, Deserialize)]
pub struct Transcript {
    pub engine: String,
    pub language: Option<String>,
    pub text: String,
    pub segments: Vec<Segment>,
    pub languages: Vec<String>,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker_label_method: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

impl Transcript {
    fn parse(bytes: &[u8], engine: &'static str) -> Result<Self> {
        let input: ModelOutput =
            serde_json::from_slice(bytes).context("Invalid transcription output")?;
        let mut segments = Vec::with_capacity(input.transcription.len());
        let mut languages = std::collections::BTreeSet::new();
        for model in input.transcription {
            ensure!(
                model.offsets.from <= model.offsets.to,
                "Invalid transcription timestamps"
            );
            let text = model.text.trim();
            if !text.is_empty() {
                if let Some(lang) = model.language {
                    languages.insert(lang);
                }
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
            engine: engine.into(),
            language: input.result.and_then(|r| r.language),
            text,
            segments,
            languages: languages.into_iter().collect(),
            duration_ms: 0,
            speaker_label_method: None,
        })
    }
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
        let backend = options.backend.unwrap_or(self.settings.default_backend);
        if backend == Backend::Cohere {
            ensure!(
                [
                    "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt",
                    "vi", "zh"
                ]
                .contains(&language.as_str()),
                "Cohere does not support this language code; select Qwen or use auto"
            );
        }
        self.model(backend)?;
        let engine = match backend {
            Backend::Cohere => "cohere-transcribe-2.0-bf16",
            Backend::Qwen => "qwen3-asr-1.7b",
        };
        let overlap = if backend == Backend::Cohere {
            COHERE_OVERLAP_SECONDS
        } else {
            0
        };
        let step = WINDOW_SECONDS - 2 * overlap;
        let _lease = acquire(&self.lock).await?;
        let scratch = tempfile::tempdir()?;
        let wav = scratch.path().join("input.wav");
        let mut worker = None;
        let diarize = options.diarize.unwrap_or(false);
        let frame_bytes = if diarize { 4 } else { 2 };
        let mut decoder = Command::new(self.settings.ffmpeg.as_ref().unwrap())
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-xerror",
                "-protocol_whitelist",
                "file,pipe",
                "-format_whitelist",
                "aac,aiff,caf,flac,matroska,webm,mov,mp3,ogg,wav",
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
        let mut pcm = vec![0u8; WINDOW_SECONDS * SAMPLE_RATE * frame_bytes];
        let overlap_bytes = overlap * SAMPLE_RATE * frame_bytes;
        let fixed_step_bytes = step * SAMPLE_RATE * frame_bytes;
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
            let final_chunk = len < pcm.len();
            let cut = if !final_chunk && backend == Backend::Qwen {
                quiet_cut(&pcm, frame_bytes)
            } else {
                len
            };
            let span_ms = (cut / frame_bytes / 16) as u64;
            if len > 0 && pcm[..cut].iter().any(|&byte| byte != 0) {
                let mono = if diarize {
                    pcm[..cut]
                        .chunks_exact(4)
                        .flat_map(|f| {
                            let l = i32::from(i16::from_le_bytes([f[0], f[1]]));
                            let r = i32::from(i16::from_le_bytes([f[2], f[3]]));
                            (((l + r) / 2) as i16).to_le_bytes()
                        })
                        .collect::<Vec<_>>()
                } else {
                    pcm[..cut].to_vec()
                };
                tokio::fs::write(&wav, wav_bytes(&mono, 1)).await?;
                if worker.is_none() {
                    worker = Some(Worker::start(self, backend, &language, scratch.path())?);
                }
                let chunk = worker.as_mut().unwrap().transcribe(&wav, engine).await?;
                if !chunk.segments.is_empty() {
                    languages.extend(chunk.languages);
                    languages.extend(chunk.language);
                }
                merge(
                    &mut segments,
                    chunk.segments,
                    &pcm[..cut],
                    base_ms,
                    span_ms,
                    final_chunk,
                    diarize,
                    overlap as u64 * 1000,
                );
            }
            if final_chunk {
                break base_ms + span_ms;
            }
            let advance = if backend == Backend::Qwen {
                cut
            } else {
                fixed_step_bytes
            };
            pcm.copy_within(advance..len, 0);
            saved_bytes = if backend == Backend::Qwen {
                len - cut
            } else {
                2 * overlap_bytes
            };
            base_ms += (advance / frame_bytes / 16) as u64;
        };
        ensure!(
            decoder.wait().await?.success(),
            "FFmpeg could not decode the complete audio"
        );
        ensure!(duration_ms > 0, "Audio contains no samples");
        let segments = if backend == Backend::Cohere {
            group_words(segments)
        } else {
            segments
        };
        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let languages: Vec<_> = languages.into_iter().collect();
        Ok(Transcript {
            engine: engine.into(),
            language: (languages.len() == 1).then(|| languages[0].clone()),
            languages,
            text,
            segments,
            duration_ms,
            speaker_label_method: diarize.then(|| "stereo_channel_dominance".into()),
        })
    }
}

// Qwen reports window-level positions, so choose a quiet cut rather than
// guessing which boundary words belong to an overlapping window.
fn quiet_cut(pcm: &[u8], frame_bytes: usize) -> usize {
    let block = SAMPLE_RATE / 50 * frame_bytes;
    let start = pcm.len().saturating_sub(2 * SAMPLE_RATE * frame_bytes);
    let mut best = (u64::MAX, pcm.len());
    for (i, chunk) in pcm[start..].chunks_exact(block).enumerate().rev() {
        let energy = chunk
            .chunks_exact(2)
            .map(|x| {
                let sample = i64::from(i16::from_le_bytes([x[0], x[1]]));
                (sample * sample) as u64
            })
            .sum();
        if energy < best.0 {
            best = (energy, start + (i + 1) * block);
        }
    }
    best.1
}

// Word boundaries are used for overlap ownership; consumers get readable
// timestamped phrases, without merging distinct channels or long pauses.
fn group_words(segments: Vec<Segment>) -> Vec<Segment> {
    let mut grouped: Vec<Segment> = Vec::new();
    for segment in segments {
        if let Some(last) = grouped.last_mut()
            && last.speaker == segment.speaker
            && !last.text.ends_with(['.', '!', '?', '。', '！', '？'])
            && segment.start_ms <= last.end_ms.saturating_add(850)
            && segment.end_ms.saturating_sub(last.start_ms) <= 12_000
            && last.text.split_whitespace().count() < 30
        {
            last.text.push(' ');
            last.text.push_str(&segment.text);
            last.end_ms = last.end_ms.max(segment.end_ms);
        } else {
            grouped.push(segment);
        }
    }
    grouped
}

fn merge(
    output: &mut Vec<Segment>,
    chunk: Vec<Segment>,
    pcm: &[u8],
    base_ms: u64,
    span_ms: u64,
    final_chunk: bool,
    diarize: bool,
    overlap_ms: u64,
) {
    for mut s in chunk {
        s.end_ms = s.end_ms.min(span_ms);
        s.start_ms = s.start_ms.min(s.end_ms);
        let mid = s.start_ms + (s.end_ms - s.start_ms) / 2;
        if (base_ms > 0 && mid < overlap_ms) || (!final_chunk && mid >= span_ms - overlap_ms) {
            continue;
        }
        if diarize {
            s.speaker = channel_speaker(pcm, s.start_ms, s.end_ms).map(str::to_owned);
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
        let t = Transcript::parse(br#"{"transcription":[{"offsets":{"from":200,"to":900},"text":"Hello."},{"offsets":{"from":901,"to":920},"text":" "},{"offsets":{"from":1000,"to":1100},"text":"Hola."}]}"#, "cohere").unwrap();
        assert_eq!(t.text, "Hello. Hola.");
        assert_eq!(t.segments.len(), 2);
        assert_eq!(t.segments[1].start_ms, 1000);
        assert_eq!(t.segments[1].end_ms, 1100);
    }

    #[tokio::test]
    async fn models_share_one_lease_across_engine_instances() {
        let scratch = tempfile::tempdir().unwrap();
        let lock = scratch.path().join("lease");
        let first = acquire(&lock).await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), acquire(&lock))
                .await
                .is_err()
        );
        drop(first);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), acquire(&lock))
                .await
                .unwrap()
                .is_ok()
        );
    }

    #[test]
    fn presents_aligned_words_as_readable_phrases() {
        let words = vec![
            Segment {
                start_ms: 100,
                end_ms: 200,
                text: "Test".into(),
                speaker: None,
            },
            Segment {
                start_ms: 200,
                end_ms: 400,
                text: "phrase.".into(),
                speaker: None,
            },
            Segment {
                start_ms: 410,
                end_ms: 600,
                text: "Next.".into(),
                speaker: None,
            },
        ];
        let phrases = group_words(words);
        assert_eq!(phrases.len(), 2);
        assert_eq!(phrases[0].text, "Test phrase.");
        assert_eq!(phrases[0].end_ms, 400);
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
        let t = Transcript::parse(br#"{"transcription":[{"offsets":{"from":1000,"to":2000},"text":"duplicate"},{"offsets":{"from":6000,"to":7000},"text":"final words"}]}"#, "qwen").unwrap();
        let mut out = Vec::new();
        merge(
            &mut out,
            t.segments,
            &[],
            3_600_000,
            7000,
            true,
            false,
            3000,
        );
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
                "qwen"
            )
            .is_err()
        );
    }
}
