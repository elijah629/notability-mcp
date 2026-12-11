use std::{fs::File, io::{self, Write}, path::Path};

use anyhow::{Context, Result};
use notability_render::Recording;
use notability_transcription::{Options, Transcript};
use sha2::{Digest, Sha256};

use crate::{config::Config, state::State};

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


pub fn doctor(config: &Config) -> Result<()> {
    if let Some(engine) = &config.audio { engine.doctor()?; }
    Ok(())
}

pub fn transcribe(config: &Config, state: &State, recording: &Recording) -> Result<NoteTranscript> {
    let engine = config.audio.as_ref().context("Configure [transcription] to process note recordings")?;
    let audio = hash_file(&recording.path)?;
    let key = format!("{}:{audio}", engine.cache_identity()?);
    if let Some(cached) = state.lookup_transcript(&key)? {
        return Ok(NoteTranscript(serde_json::from_str(&cached)?));
    }
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let transcript = runtime.block_on(engine.transcribe(&recording.path, Options::default()))?;
    state.save_transcript(&key, &serde_json::to_string(&transcript)?)?;
    Ok(NoteTranscript(transcript))
}

pub struct NoteTranscript(Transcript);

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

impl NoteTranscript {
    pub fn as_markdown(&self) -> String {
        let mut body = String::new();
        if let Some(language) = self.0.language.as_deref()
        {
            body.push_str(&format!(
                "Language: {}\n\n",
                crate::pipeline::markdown_text(language)
            ));
        }
        let mut any = false;
        for segment in &self.0.segments {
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
                time(segment.start_ms),
                time(segment.end_ms),
                crate::pipeline::markdown_text(&text)
            ));
        }
        if !any {
            body.push_str("No speech was detected.\n");
        }
        body
    }
}
