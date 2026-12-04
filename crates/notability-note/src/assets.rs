use std::{path::Path, process::Command};

use anyhow::{Context, Result, ensure};

pub fn asset_image(bytes: &[u8]) -> Option<&'static str> {
    match image::guess_format(bytes).ok()? {
        image::ImageFormat::Png => Some("png"),
        image::ImageFormat::Jpeg => Some("jpeg"),
        _ => None,
    }
}

pub fn image_size(bytes: &[u8]) -> Option<[f32; 2]> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes));
    let (width, height) = reader.with_guessed_format().ok()?.into_dimensions().ok()?;
    Some([width as f32, height as f32])
}

pub fn math_size(latex: &str, font_size: f32) -> [f32; 2] {
    [((latex.chars().count() as f32) * font_size * 0.65).clamp(font_size, 550.0), font_size * 2.0]
}

pub fn pdf_aspect(path: &Path, page: u32) -> Result<f32> {
    ensure!(page > 0, "PDF pages are numbered from 1");
    let output = Command::new("pdfinfo")
        .env("LC_ALL", "C")
        .args(["-f", &page.to_string(), "-l", &page.to_string()])
        .arg(path)
        .output()
        .context("Run pdfinfo from Poppler")?;
    ensure!(output.status.success(), "Cannot read requested PDF page");
    let text = std::str::from_utf8(&output.stdout)?;
    let dimensions = text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.starts_with("Page") && key.ends_with("size")).then_some(value)
    }).context("Missing PDF page dimensions")?;
    let mut words = dimensions.split_whitespace();
    let width: f32 = words.next().context("Missing width")?.parse()?;
    let height: f32 = words.nth(1).context("Missing height")?.parse()?;
    let rotated = text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.starts_with("Page") && key.ends_with("rot")).then_some(value.trim())
    }).is_some_and(|value| matches!(value, "90" | "270" | "-90" | "-270"));
    ensure!(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0, "Invalid PDF page dimensions");
    Ok(if rotated { width / height } else { height / width })
}
