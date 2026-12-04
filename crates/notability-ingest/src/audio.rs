use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::Path,
    process::{Command, Stdio},
    time::SystemTime,
};

use anyhow::{Context, Result, ensure};
use notability_render::Recording;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{config::Config, state::State};

const ENGINE_REVISION: &str = "parakeet-tdt-v3-fluidaudio-0.15.4-vocab-timings-v2";

#[derive(Debug, Deserialize, Serialize)]
pub struct Transcript {
    #[serde(default)]
    result: Option<Language>,
    transcription: Vec<Segment>,
}

#[derive(Debug, Deserialize, Serialize)]
struct Language {
    #[serde(default)]
    language: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct Segment {
    offsets: Offsets,
    text: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct Offsets {
    from: u64,
    to: u64,
}

pub struct ModelIdentity {
    stamp: (u64, SystemTime),
    fingerprint: String,
}

fn stamp(path: &Path) -> Result<(u64, SystemTime)> {
    let metadata = fs::metadata(path).with_context(|| format!("Open {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() > 0,
        "Missing or empty {}",
        path.display()
    );
    Ok((metadata.len(), metadata.modified()?))
}

pub fn hash_file(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut File::open(path)?, &mut DigestWriter(&mut digest))?;
    Ok(format!("{:x}", digest.finalize()))
}

pub fn hash_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct DigestWriter<'a>(&'a mut Sha256);

impl Write for DigestWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn fingerprint(config: &Config, current: &mut Option<ModelIdentity>) -> Result<String> {
    let metadata = stamp(&config.parakeet_cli)?;
    if let Some(current) = current.as_ref()
        && current.stamp == metadata
    {
        return Ok(current.fingerprint.clone());
    }
    let binary = hash_file(&config.parakeet_cli)?;
    let fingerprint = hash_bytes(format!("{ENGINE_REVISION}:{binary}").as_bytes());
    *current = Some(ModelIdentity {
        stamp: metadata,
        fingerprint: fingerprint.clone(),
    });
    Ok(fingerprint)
}

fn run_local(command: &mut Command, name: &str, scratch: &Path) -> Result<()> {
    let mut log = tempfile::tempfile_in(scratch)?;
    let status = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log.try_clone()?)
        .status()
        .with_context(|| format!("Start {name}"))?;
    if !status.success() {
        use std::io::{Seek, SeekFrom};
        let offset = log.metadata()?.len().saturating_sub(3072);
        log.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::new();
        log.take(3072).read_to_end(&mut bytes)?;
        anyhow::bail!(
            "{name} exited with {status}: {}",
            String::from_utf8_lossy(&bytes).trim()
        );
    }
    Ok(())
}

pub fn doctor(config: &Config) -> Result<()> {
    for (path, name, argument) in [
        (&config.ffmpeg, "FFmpeg", "-version"),
        (&config.parakeet_cli, "notability-parakeet", "--version"),
    ] {
        let output = Command::new(path)
            .arg(argument)
            .output()
            .with_context(|| format!("Start {name}"))?;
        let valid = output.status.success();
        ensure!(valid, "{name} failed its command-line check");
    }
    stamp(&config.parakeet_cli)?;
    Ok(())
}

fn decode(json: &str) -> Result<Transcript> {
    let transcript: Transcript = serde_json::from_str(json).context("Read Parakeet JSON")?;
    ensure!(
        transcript
            .transcription
            .iter()
            .all(|segment| segment.offsets.from <= segment.offsets.to),
        "Parakeet returned invalid timestamp ranges"
    );
    validate_repetition(&transcript)?;
    Ok(transcript)
}

// Catch catastrophic repeated phrases without rejecting ordinary repeated words.
fn validate_repetition(transcript: &Transcript) -> Result<()> {
    let mut previous = String::new();
    let mut streak = 0;
    for segment in &transcript.transcription {
        let words: Vec<String> = segment.text.split_whitespace()
            .map(|word| word.trim_matches(|c: char| c.is_ascii_punctuation()).to_lowercase())
            .filter(|word| !word.is_empty())
            .collect();
        let normalized = words.join(" ");
        if words.len() >= 3 && normalized == previous {
            streak += 1;
            ensure!(streak < 5, "Repeated ASR segments detected");
        } else {
            streak = 1;
        }
        previous = normalized;
        for width in 1..=12 {
            if words.len() < width * 8 { break; }
            for window in words.windows(width * 8) {
                if window.chunks_exact(width).all(|part| part == &window[..width]) {
                    anyhow::bail!("Repeated ASR phrase detected");
                }
            }
        }
    }
    Ok(())
}

pub fn transcribe(
    config: &Config,
    state: &State,
    model: &mut Option<ModelIdentity>,
    recording: &Recording,
    scratch: &Path,
    note_context: &str,
) -> Result<Transcript> {
    let audio = hash_file(&recording.path)?;
    let fingerprint = fingerprint(config, model)?;
    let vocabulary_file = config.state_dir.join("vocabulary.txt");
    let vocabulary_contexts = config.state_dir.join("vocabulary-contexts.json");
    let vocabulary = [&vocabulary_file, &vocabulary_contexts]
        .map(|file| match fs::read(file) {
            Ok(bytes) => Ok(hash_bytes(&bytes)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(String::new()),
            Err(error) => Err(error),
        });
    let [terms, contexts] = vocabulary;
    let terms = terms?;
    let contexts = contexts?;
    let vocabulary = if contexts.is_empty() {
        terms
    } else {
        format!("{terms}:{contexts}")
    };
    let context = hash_bytes(note_context.as_bytes());
    let key = format!("{fingerprint}:{audio}:{context}:{vocabulary}");
    if let Some(cached) = state.lookup_transcript(&key)? {
        return decode(&cached);
    }
    let files = tempfile::tempdir_in(scratch)?;
    let wav = files.path().join("recording.wav");
    run_local(
        Command::new(&config.ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
            ])
            .arg(&recording.path)
            .args([
                "-map",
                "0:a:0",
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&wav),
        "FFmpeg",
        files.path(),
    )?;
    let output = files.path().join("transcript.json");
    run_local(
        Command::new(&config.parakeet_cli)
            .arg(&wav).arg(&output)
            .env("NOTABILITY_VOCABULARY_CONTEXT", note_context)
            .env("NOTABILITY_VOCABULARY_FILE", &vocabulary_file)
            .env("NOTABILITY_VOCABULARY_CONTEXTS", &vocabulary_contexts)
            .env("NOTABILITY_MODELS_DIR", config.root_dir.join("ml/models"))
            .env("TMPDIR", files.path()),
        "Parakeet TDT v3",
        files.path(),
    )?;
    let json = fs::read_to_string(&output)
        .context("Parakeet did not produce a transcript")?;
    let transcript = decode(&json)?;
    state.save_transcript(&key, &serde_json::to_string(&transcript)?)?;
    Ok(transcript)
}

fn time(milliseconds: u64) -> String {
    let seconds = milliseconds / 1000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        milliseconds % 1000
    )
}

impl Transcript {
    pub fn markdown(&self) -> String {
        let mut body = String::new();
        if let Some(language) = self
            .result
            .as_ref()
            .and_then(|result| result.language.as_deref())
        {
            body.push_str(&format!(
                "Language: {}\n\n",
                crate::pipeline::markdown_text(language)
            ));
        }
        let mut any = false;
        for segment in &self.transcription {
            let text = segment
                .text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if text.is_empty() {
                continue;
            }
            any = true;
            body.push_str(&format!(
                "- `{} – {}` {}\n",
                time(segment.offsets.from),
                time(segment.offsets.to),
                crate::pipeline::markdown_text(&text)
            ));
        }
        if !any {
            body.push_str("No speech was detected.\n");
        }
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_repeated_phrases_and_segments() {
        let segment = |text: &str| Segment {
            offsets: Offsets { from: 0, to: 1000 },
            text: text.into(),
        };
        let transcript = Transcript {
            result: None,
            transcription: (0..8).map(|_| segment("I'm going to ask you a question.")).collect(),
        };
        assert!(validate_repetition(&transcript).is_err());
        let transcript = Transcript {
            result: None,
            transcription: vec![segment(&"one two three ".repeat(8))],
        };
        assert!(validate_repetition(&transcript).is_err());
        let transcript = Transcript {
            result: None,
            transcription: vec![segment("This is a test. This is a test.")],
        };
        assert!(validate_repetition(&transcript).is_ok());
    }
}
