use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

pub type Point = [f64; 2];
pub type Color = [f64; 4];
pub type Rect = [f64; 4];
pub const BLACK: Color = [0.0, 0.0, 0.0, 1.0];
pub const WHITE: Color = [1.0, 1.0, 1.0, 1.0];

#[derive(Serialize)]
pub struct Scene {
    pub pages: Vec<Page>,
}

#[derive(Serialize)]
pub struct Page {
    pub size: Point,
    pub paper: Color,
    pub rule: &'static str,
    pub background: Option<Background>,
    pub marks: Vec<Mark>,
}

impl Page {
    pub fn new(size: Point) -> Result<Self> {
        ensure!(
            size.iter().all(|value| (32.0..=20_000.0).contains(value)),
            "Invalid note page dimensions"
        );
        Ok(Self {
            size,
            paper: WHITE,
            rule: "plain",
            background: None,
            marks: Vec::new(),
        })
    }
}

#[derive(Clone, Serialize)]
pub struct Background {
    pub path: PathBuf,
    pub page: usize,
}

#[derive(Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Mark {
    Ink {
        /// Raw curve ordinal in the top-level legacy SpatialHash, if present.
        #[serde(skip_serializing_if = "Option::is_none")]
        native_curve_index: Option<usize>,
        start: Point,
        segments: Vec<Segment>,
        width: f64,
        color: Color,
        dash: Vec<f64>,
        highlight: bool,
        fill: Option<Color>,
    },
    Image {
        path: PathBuf,
        rect: Rect,
        crop: Option<Rect>,
        normalized_crop: bool,
        rotation: f64,
    },
    Outline {
        commands: Vec<OutlineCommand>,
        color: Color,
    },
    Card {
        rect: Rect,
        rotation: f64,
        paper: Color,
        rule: &'static str,
    },
    Equation {
        path: PathBuf,
        rect: Rect,
        rotation: f64,
    },
    Text {
        rect: Rect,
        text: String,
        font: String,
        size: f64,
        rotation: f64,
        color: Color,
        runs: Vec<TextRun>,
        fill: Option<Color>,
        // Main text is flowed over a continuous set of pages.
        start: usize,
    },
}

#[derive(Clone, Serialize)]
pub struct TextRun {
    pub range: [usize; 2],
    pub font: Option<String>,
    pub size: Option<f64>,
    pub color: Option<Color>,
    pub underline: bool,
    pub strike: bool,
    pub baseline: Option<f64>,
}

#[derive(Clone, Serialize)]
pub struct OutlineCommand {
    pub kind: u8,
    pub points: Vec<Point>,
}

#[derive(Clone, Serialize)]
pub struct Segment {
    pub end: Point,
    pub controls: Option<[Point; 2]>,
    pub weight: f64,
    pub opacity: f64,
}

impl Mark {
    pub fn translate_y(&mut self, delta: f64) {
        match self {
            Self::Ink {
                start, segments, ..
            } => {
                start[1] += delta;
                for segment in segments {
                    segment.end[1] += delta;
                    for point in segment.controls.iter_mut().flatten() {
                        point[1] += delta;
                    }
                }
            }
            Self::Outline { commands, .. } => {
                for point in commands.iter_mut().flat_map(|command| &mut command.points) {
                    point[1] += delta;
                }
            }
            Self::Image { rect, .. }
            | Self::Text { rect, .. }
            | Self::Card { rect, .. }
            | Self::Equation { rect, .. } => rect[1] += delta,
        }
    }

    pub fn y_bounds(&self) -> (f64, f64) {
        match self {
            Self::Ink {
                start,
                segments,
                width,
                ..
            } => {
                let (low, high) = segments
                    .iter()
                    .flat_map(|segment| {
                        std::iter::once(segment.end).chain(segment.controls.into_iter().flatten())
                    })
                    .fold((start[1], start[1]), |(low, high), point| {
                        (low.min(point[1]), high.max(point[1]))
                    });
                (low - width, high + width)
            }
            Self::Outline { commands, .. } => commands
                .iter()
                .flat_map(|command| &command.points)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), point| {
                    (low.min(point[1]), high.max(point[1]))
                }),
            Self::Image { rect, rotation, .. }
            | Self::Text { rect, rotation, .. }
            | Self::Card { rect, rotation, .. }
            | Self::Equation { rect, rotation, .. } => {
                let margin = if *rotation == 0.0 {
                    0.0
                } else {
                    rect[2].hypot(rect[3]) / 2.0
                };
                (rect[1] - margin, rect[1] + rect[3] + margin)
            }
        }
    }
}

pub fn rgba(bytes: &[u8]) -> Color {
    std::array::from_fn(|i| f64::from(bytes[i]) / 255.0)
}

unsafe extern "C" {
    fn note_text_visible(mark: *const u8, len: usize) -> isize;
    fn note_pdf_pages(path: *const std::ffi::c_char) -> usize;
    fn note_pdf_size(path: *const std::ffi::c_char, page: usize, size: *mut f64) -> bool;
    fn note_write_pdf(
        scene: *const u8,
        len: usize,
        path: *const std::ffi::c_char,
        error: *mut u8,
        error_len: usize,
    ) -> bool;
}

pub fn pdf_pages(path: &Path) -> Result<usize> {
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
    // Quartz borrows the null-terminated path for the duration of the call.
    let pages = unsafe { note_pdf_pages(path.as_ptr()) };
    ensure!(
        pages > 0 && pages <= 1000,
        "Imported PDF is unreadable, locked, or too large"
    );
    Ok(pages)
}

pub fn pdf_size(path: &Path, page: usize) -> Result<Point> {
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
    let mut size = [0.0; 2];
    // The bridge writes exactly two doubles on success.
    ensure!(
        unsafe { note_pdf_size(path.as_ptr(), page, size.as_mut_ptr()) },
        "Invalid imported PDF page {page}"
    );
    Ok(size)
}

impl Scene {
    pub fn write(&self, output: &Path) -> Result<()> {
        ensure!(
            (1..=1000).contains(&self.pages.len()),
            "Invalid note page count"
        );
        let scene = serde_json::to_vec(self)?;
        let path = std::ffi::CString::new(output.as_os_str().as_encoded_bytes())?;
        let mut error = [0; 512];
        // The data is borrowed and the error buffer is writable for this synchronous call.
        let success = unsafe {
            note_write_pdf(
                scene.as_ptr(),
                scene.len(),
                path.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if !success {
            let message = String::from_utf8_lossy(
                &error[..error
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(error.len())],
            );
            return Err(anyhow::anyhow!("{message}")).context("Render note with Quartz");
        }
        ensure!(
            pdf_pages(output)? == self.pages.len(),
            "Rendered PDF page count mismatch"
        );
        Ok(())
    }
}

pub fn text_length(mark: &Mark) -> usize {
    if let Mark::Text { text, .. } = mark {
        text.encode_utf16().count()
    } else {
        0
    }
}

pub fn text_visible(mark: &Mark) -> Result<usize> {
    if let Mark::Text { rect, .. } = mark {
        ensure!(rect[2] > 0.0 && rect[3] > 0.0, "Invalid text frame");
    }
    let data = serde_json::to_vec(mark)?;
    // The bridge borrows the encoded text mark for this synchronous call.
    let visible = unsafe { note_text_visible(data.as_ptr(), data.len()) };
    ensure!(visible > 0, "Text does not fit on the note page");
    Ok(visible as usize)
}
