//! ANSI formatting exclusively for interactive terminal output.
//! Files, redirected output, and machine-readable JSON remain unmodified.
use std::{fmt, io::{self, IsTerminal, Write}, sync::OnceLock};

const RESET: &str = "\x1b[0m";
const CYAN: &str = "\x1b[36m";
const BOLD_CYAN: &str = "\x1b[1;36m";
const BOLD_GREEN: &str = "\x1b[1;32m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[1;31m";
const DIM: &str = "\x1b[2m";
const BOLD: &str = "\x1b[1m";

fn enabled(tty: bool) -> bool {
    if std::env::var_os("NO_COLOR").is_some() { return false; }
    if std::env::var("CLICOLOR_FORCE").is_ok_and(|s| s != "0" && !s.is_empty()) { return true; }
    tty && std::env::var("TERM").map_or(true, |term| term != "dumb")
}

fn paint(line: &str) -> String {
    let trimmed = line.trim_start();
    let color = if trimmed.starts_with("diffmath:") || trimmed.starts_with("ERROR") {
        RED
    } else if trimmed.starts_with("WARNING") || trimmed.starts_with("unknown ") || trimmed.starts_with("rejected ") || trimmed.starts_with("rejection example") || trimmed.starts_with("excluded symbol") {
        YELLOW
    } else if trimmed.starts_with("=== ") || trimmed.starts_with("Datasets:") || trimmed.starts_with("Vocabulary:") || trimmed.starts_with("Symbol aliases:") {
        BOLD_CYAN
    } else if trimmed.starts_with("Saved ") || trimmed.starts_with("Prepared:") || trimmed.starts_with("Migrated to ") || trimmed.starts_with("Combined unique samples:") || trimmed.starts_with("Prepared combined corpus:") || trimmed.starts_with("Selected samples:") || trimmed.starts_with("Already migrated") {
        BOLD_GREEN
    } else if trimmed.starts_with("alias ") || trimmed.starts_with("Using cached") || trimmed.starts_with("Merged ") {
        GREEN
    } else if trimmed.starts_with("valid ") || trimmed.starts_with("samples ") {
        CYAN
    } else if trimmed.starts_with("profile ") || trimmed.starts_with("skipped ") {
        DIM
    } else if trimmed.starts_with("Importing ") || trimmed.starts_with("Run:") || trimmed.starts_with("Progress:") || trimmed.starts_with("Next:") {
        BOLD
    } else if trimmed.starts_with("Usage:") || trimmed.starts_with("Source records:") || trimmed.starts_with("Vocabulary filter:") || trimmed.starts_with("Batch:") || trimmed.starts_with("Intervals:") || trimmed.starts_with("Limits:") || trimmed.starts_with("Corpus:") || trimmed.starts_with("Stage:") || trimmed.starts_with("Model:") {
        BOLD_CYAN
    } else if trimmed.starts_with("  ") || trimmed.starts_with("--") {
        DIM
    } else {
        CYAN
    };
    if trimmed.starts_with("step ") {
        // Preserve original column alignment. Only split the already-formatted
        // periodic line into three colored spans; no float parsing or GPU work.
        if let Some((prefix, metrics)) = line.split_once(" expr/s") {
            return format!("{BOLD_CYAN}{prefix}{GREEN} expr/s{RESET}{metrics}");
        }
        return format!("{BOLD_CYAN}{line}{RESET}");
    }
    if line.contains(" | ") {
        let mut out = String::new();
        for (index, part) in line.split(" | ").enumerate() {
            if index > 0 { out.push_str(DIM); out.push_str(" │ "); out.push_str(RESET); }
            let style = if index == 0 && !color.is_empty() { color }
                else if part.contains("unknown") || part.contains("rejected") { YELLOW }
                else if part.contains("usable") || part.contains("samples/s") || part.contains("recovered") { GREEN }
                else { CYAN };
            out.push_str(style);
            out.push_str(part);
            out.push_str(RESET);
        }
        return out;
    }
    if color.is_empty() { line.to_owned() } else { format!("{color}{line}{RESET}") }
}

fn write_line(mut target: impl Write, color: bool, message: fmt::Arguments<'_>) {
    if !color {
        let _ = writeln!(target, "{message}");
        return;
    }
    let message = message.to_string();
    for line in message.split('\n') {
        let _ = writeln!(target, "{}", paint(line));
    }
}

pub fn stderr(message: fmt::Arguments<'_>) {
    static COLOR: OnceLock<bool> = OnceLock::new();
    let color = *COLOR.get_or_init(|| enabled(io::stderr().is_terminal()));
    write_line(io::stderr().lock(), color, message);
}

pub fn stdout(message: fmt::Arguments<'_>) {
    static COLOR: OnceLock<bool> = OnceLock::new();
    let color = *COLOR.get_or_init(|| enabled(io::stdout().is_terminal()));
    write_line(io::stdout().lock(), color, message);
}

#[macro_export]
macro_rules! term_out {
    ($($arg:tt)*) => { $crate::terminal::stdout(format_args!($($arg)*)) };
}

#[macro_export]
macro_rules! term_err {
    ($($arg:tt)*) => { $crate::terminal::stderr(format_args!($($arg)*)) };
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn colored_metric_line_preserves_original_alignment() {
        let plain = "step     1000  370.1 expr/s  loss 0.1  grad 0.5";
        let colored = paint(plain);
        assert!(colored.contains("\x1b["));
        let stripped = [RESET, CYAN, BOLD_CYAN, BOLD_GREEN, GREEN, YELLOW, RED, DIM, BOLD]
            .into_iter().fold(colored, |line, color| line.replace(color, ""));
        assert_eq!(stripped, plain);
    }

    #[test]
    fn redirected_output_stays_exact() {
        let mut output = Vec::new();
        write_line(&mut output, false, format_args!("step     1000  370.1 expr/s  loss 0.1"));
        assert_eq!(output, b"step     1000  370.1 expr/s  loss 0.1\n");
        assert!(paint("WARNING: unknown").contains("\x1b[33m"));
    }
}
