use crate::{
    archive::{self, Keyed, Note, Stroke},
    plist::{Node, Tree},
};
use anyhow::{Context, Result, ensure};
use ink_layout::{Drawing, Glyph};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs,
    io::Write as _,
    path::Path,
    process::{Command, Stdio},
};

pub fn xml(v: &str) -> String {
    v.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

type Point = [f32; 2];
#[derive(Deserialize, Serialize)]
pub struct Page {
    pub width: f32,
    pub height: f32,
    pub top: f32,
    pub pdf: Option<(String, u32)>,
}

pub fn pages(key: &Keyed<'_>) -> Vec<Page> {
    let rich = key.rich_text();
    let paper = key
        .paper_model()
        .and_then(|m| key.get(m, "documentPaperAttributes"));
    let is_a4 = paper
        .and_then(|p| key.get(p, "paperSize"))
        .and_then(Node::string)
        == Some("a4");
    let landscape = paper
        .and_then(|p| key.get(p, "paperOrientation"))
        .and_then(Node::string)
        == Some("landscape");
    let width = rich
        .and_then(|r| key.get(r, "reflowState"))
        .and_then(|r| key.get(r, "pageWidthInDocumentCoordsKey"))
        .and_then(Node::real)
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 100_000.0)
        .map(|v| v as f32)
        .unwrap_or(if is_a4 { 593.33 } else { 610.0 });
    let aspect: f32 = if is_a4 { 297.0 / 210.0 } else { 792.0 / 612.0 };
    let height = width * if landscape { aspect.recip() } else { aspect };
    let layouts = key
        .paper_model()
        .and_then(|m| key.get(m, "pageLayoutArray"))
        .or_else(|| rich.and_then(|r| key.get(r, "pageLayoutArray")))
        .map(|p| key.array(p))
        .unwrap_or_default();
    if layouts.is_empty() {
        return vec![Page {
            width,
            height,
            top: 0.0,
            pdf: None,
        }];
    }
    layouts
        .into_iter()
        .enumerate()
        .map(|(i, l)| {
            let pdf = (|| {
                let file = key
                    .get(l, "kPageLayoutPDFFileNameKey")
                    .and_then(Node::string)?;
                let page = key
                    .get(l, "kPageLayoutPDFPageNumberKey")
                    .and_then(Node::int)?;
                Some((file.to_string(), u32::try_from(page).ok()?))
            })();
            Page {
                width,
                height,
                top: i as f32 * height,
                pdf,
            }
        })
        .collect()
}

fn coord(value: &str) -> Option<Point> {
    let mut parts = value
        .trim()
        .strip_prefix('{')?
        .strip_suffix('}')?
        .split(',');
    let x: f32 = parts.next()?.trim().parse().ok()?;
    let y: f32 = parts.next()?.trim().parse().ok()?;
    (x.is_finite() && y.is_finite() && parts.next().is_none()).then_some([x, y])
}

fn pair(node: Node<'_>) -> Option<Point> {
    let x = node.at(0)?.real()? as f32;
    let y = node.at(1)?.real()? as f32;
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

fn color([r, g, b, a]: [f32; 4]) -> String {
    format!("rgba({},{},{},{})", r * 255.0, g * 255.0, b * 255.0, a)
}
fn rgba(node: Node<'_>) -> Option<[f32; 4]> {
    let v = node
        .items()
        .map(|n| n.real().map(|f| f.clamp(0.0, 1.0) as f32))
        .collect::<Option<Vec<_>>>()?;
    v.try_into().ok()
}

pub fn stroke_svg(stroke: &Stroke) -> String {
    let Some(&[x, y]) = stroke.points.first() else {
        return String::new();
    };
    let width = stroke.width.unwrap_or(1.6);
    let mut c = stroke.color.unwrap_or([0, 0, 0, 255]);
    if matches!(stroke.style, Some(2 | 4)) && c[3] == 255 {
        c[3] = 105;
    }
    let color = color(c.map(|v| f32::from(v) / 255.0));
    if stroke.points.len() == 1 {
        return format!(
            r#"<circle cx="{x}" cy="{y}" r="{}" fill="{color}"/>"#,
            width / 2.0
        );
    }
    let mut path = format!("M{x} {y}");
    if (stroke.points.len() - 1).is_multiple_of(3) {
        for c in stroke.points[1..].as_chunks::<3>().0 {
            write!(
                path,
                " C{} {},{} {},{} {}",
                c[0][0], c[0][1], c[1][0], c[1][1], c[2][0], c[2][1]
            )
            .unwrap();
        }
    } else {
        for [x, y] in &stroke.points[1..] {
            write!(path, " L{x} {y}").unwrap();
        }
    }
    format!(
        r#"<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>"#
    )
}

fn partial_path(raw: &[u8]) -> Option<String> {
    let count = u32::from_le_bytes(raw.get(4..8)?.try_into().ok()?) as usize;
    let offset = 8_usize.checked_add(count)?;
    let commands = raw.get(8..offset)?;
    let (values, remainder) = raw.get(offset..)?.as_chunks::<16>();
    let mut values = values.iter();
    let mut path = String::new();
    for command in commands {
        let (kind, points) = match command {
            0 => ("M", 1),
            1 => ("L", 1),
            2 => ("Q", 2),
            3 => ("C", 3),
            4 => ("Z", 0),
            _ => return None,
        };
        write!(path, "{kind}").ok()?;
        for _ in 0..points {
            let xy = values.next()?;
            let x = f64::from_le_bytes(xy[..8].try_into().ok()?);
            let y = f64::from_le_bytes(xy[8..].try_into().ok()?);
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            write!(path, "{x} {y} ").ok()?;
        }
    }
    (values.next().is_none() && remainder.is_empty()).then_some(path)
}

fn shape_svg(shape: Node<'_>, kind: &str) -> Option<String> {
    let appearance = shape.get("appearance")?;
    let stroke = color(rgba(appearance.get("strokeColor")?.get("rgba")?)?);
    let fill = appearance
        .get("fillColor")
        .and_then(|v| v.get("rgba"))
        .and_then(rgba)
        .map(color)
        .unwrap_or_else(|| "none".into());
    let width = appearance.get("strokeWidth")?.real()?;
    let style = format!(
        r#"fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round""#
    );
    match kind {
        "line" => {
            let [x1, y1] = pair(shape.get("startPt")?)?;
            let [x2, y2] = pair(shape.get("endPt")?)?;
            Some(format!(
                r#"<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {style}/>"#
            ))
        }
        "triangle" | "square" | "polygon" | "rectangle" => {
            let points = shape
                .get("points")?
                .items()
                .map(pair)
                .collect::<Option<Vec<_>>>()?;
            let tag = if shape
                .get("isClosed")
                .and_then(Node::boolean)
                .unwrap_or(true)
            {
                "polygon"
            } else {
                "polyline"
            };
            Some(format!(
                r#"<{tag} points="{}" {style}/>"#,
                points
                    .iter()
                    .map(|[x, y]| format!("{x},{y}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ))
        }
        "ellipse" | "circle" => {
            let points = shape
                .get("rotatedRect")?
                .get("corners")?
                .items()
                .map(pair)
                .collect::<Option<Vec<_>>>()?;
            let [a, b, c, _]: [Point; 4] = points.try_into().ok()?;
            let center = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
            let rx = (b[0] - a[0]).hypot(b[1] - a[1]) * 0.5;
            let ry = (c[0] - b[0]).hypot(c[1] - b[1]) * 0.5;
            let angle = (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees();
            Some(format!(
                r#"<ellipse cx="{}" cy="{}" rx="{rx}" ry="{ry}" transform="rotate({angle} {} {})" {style}/>"#,
                center[0], center[1], center[0], center[1]
            ))
        }
        "partialshape" => {
            let path = partial_path(shape.get("strokePath")?.data()?)?;
            Some(format!(r#"<path d="{path}" {style}/>"#))
        }
        _ => None,
    }
}

fn b64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let a = c[0];
        let b = c.get(1).copied().unwrap_or(0);
        let d = c.get(2).copied().unwrap_or(0);
        for index in [a >> 2, ((a & 3) << 4) | (b >> 4)] {
            output.push(TABLE[index as usize].into());
        }
        output.push(if c.len() > 1 {
            TABLE[(((b & 15) << 2) | (d >> 6)) as usize].into()
        } else {
            '='
        });
        output.push(if c.len() > 2 {
            TABLE[(d & 63) as usize].into()
        } else {
            '='
        });
    }
    output
}

pub fn pdf_raster(pdf: &[u8], page: u32) -> Result<Vec<u8>> {
    ensure!(page > 0 && page <= 100_000, "invalid PDF page");
    let mut child = Command::new("gs")
        .args([
            "-q",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-dUseCropBox",
            "-sDEVICE=png16m",
            "-r106",
            "-dMaxBitmap=32000000",
            "-sOutputFile=%stdout",
        ])
        .arg(format!("-dFirstPage={page}"))
        .arg(format!("-dLastPage={page}"))
        .args(["-f", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("start Ghostscript")?;
    let mut stdin = child.stdin.take().context("Ghostscript stdin")?;
    let output = std::thread::scope(|s| {
        let input = s.spawn(move || stdin.write_all(pdf));
        let output = child.wait_with_output();
        let sent = input
            .join()
            .map_err(|_| anyhow::anyhow!("PDF input thread failed"))?;
        let output = output?;
        ensure!(
            output.status.success(),
            "Ghostscript returned {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
        sent?;
        Ok(output.stdout)
    })?;
    ensure!(
        output.starts_with(b"\x89PNG\r\n\x1a\n") && output.len() >= 24,
        "missing PDF page raster"
    );
    Ok(output)
}

pub fn asset_image(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("jpeg")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("gif")
    } else {
        None
    }
}

pub fn image_size(data: &[u8]) -> Option<Point> {
    if asset_image(data)? == "png" {
        let w = u32::from_be_bytes(data.get(16..20)?.try_into().ok()?);
        let h = u32::from_be_bytes(data.get(20..24)?.try_into().ok()?);
        return (w > 0 && h > 0).then_some([w as f32, h as f32]);
    }
    let mut cursor = 2;
    while data.get(cursor) == Some(&0xff) {
        let mut marker = *data.get(cursor + 1)?;
        while marker == 0xff {
            cursor += 1;
            marker = *data.get(cursor + 1)?;
        }
        cursor += 2;
        let len = u16::from_be_bytes(data.get(cursor..cursor + 2)?.try_into().ok()?) as usize;
        if matches!(marker,0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            let h = u16::from_be_bytes(data.get(cursor + 3..cursor + 5)?.try_into().ok()?);
            let w = u16::from_be_bytes(data.get(cursor + 5..cursor + 7)?.try_into().ok()?);
            return (w > 0 && h > 0).then_some([f32::from(w), f32::from(h)]);
        }
        if len < 2 {
            break;
        }
        cursor += len;
    }
    None
}

pub fn png_aspect(data: &[u8]) -> Option<f32> {
    let [w, h] = image_size(data)?;
    Some(h / w)
}

pub fn pdf_height(width: f32, expected: f32, raster_aspect: f32) -> f32 {
    let raster = raster_aspect * width;
    // Nominal paper dimensions avoid accumulating raster pixel rounding across pages.
    if (raster - expected).abs() < 1.0 {
        expected
    } else {
        raster
    }
}

fn image_markup(data: &[u8], at: Point, size: Point) -> Option<String> {
    let [x, y] = at;
    let [w, h] = size;
    Some(format!(
        r#"<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" href="data:image/{};base64,{}"/>"#,
        asset_image(data)?,
        b64(data)
    ))
}

fn symbol(label: &str) -> &str {
    match label {
        r"\alpha" => "α",
        r"\beta" => "β",
        r"\gamma" => "γ",
        r"\delta" => "δ",
        r"\epsilon" => "ε",
        r"\theta" => "θ",
        r"\lambda" => "λ",
        r"\mu" => "μ",
        r"\pi" => "π",
        r"\rho" => "ρ",
        r"\sigma" => "σ",
        r"\tau" => "τ",
        r"\phi" => "φ",
        r"\omega" => "ω",
        r"\Delta" => "Δ",
        r"\Sigma" => "Σ",
        r"\Omega" => "Ω",
        r"\infty" => "∞",
        r"\times" => "×",
        r"\cdot" => "·",
        r"\pm" => "±",
        r"\leq" => "≤",
        r"\geq" => "≥",
        r"\neq" => "≠",
        r"\in" => "∈",
        r"\partial" => "∂",
        r"\nabla" => "∇",
        r"\sum" => "∑",
        r"\prod" => "∏",
        r"\int" => "∫",
        r"\oint" => "∮",
        r"\div" => "÷",
        r"\approx" => "≈",
        r"\sim" => "∼",
        r"\propto" => "∝",
        r"\circ" => "∘",
        r"\rightarrow" => "→",
        r"\leftarrow" => "←",
        r"\Rightarrow" => "⇒",
        _ => label,
    }
}

fn typeset(latex: &str) -> Result<Drawing> {
    ink_layout::generate(latex.trim().trim_matches('$'), 0, &mut |label, seed| {
        let (above, below) = ink_layout::font_metrics(label);
        let width = if ["i", "l", ".", ",", "|", "(", ")"].contains(&label) {
            0.32
        } else {
            0.62
        };
        Ok(Glyph {
            run_labels: vec![],
            condition_label: None,
            label: label.into(),
            mode: "preview".into(),
            model_id: String::new(),
            decoder_sha256: String::new(),
            latent_seed: seed,
            transform: [1.0, 1.0, 0.0, 0.0],
            strokes: vec![ink_corpus::Stroke {
                points: vec![[0.0, -above], [width, below]],
                source_index: 0,
                uuid: String::new(),
                width: 1.0,
            }],
        })
    })
}

pub fn math_size(latex: &str, size: f32) -> Point {
    typeset(latex)
        .map(|d| [d.width * size, d.height * size])
        .unwrap_or([size * 8.0, size * 1.5])
}

fn math_svg(latex: &str, [x, y]: Point, size: f32, color: &str) -> Result<String> {
    let drawing = typeset(latex)?;
    let mut output = format!(r#"<g fill="{color}" transform="translate({x} {y}) scale({size})">"#);
    for glyph in drawing.glyphs {
        let [sx, sy, tx, ty] = glyph.transform;
        write!(
            output,
            r#"<text x="{tx}" y="{ty}" font-size="{}" textLength="{}" lengthAdjust="spacingAndGlyphs" font-family="serif">{}</text>"#,
            sy * 1.28,
            sx * glyph.strokes[0].points[1][0],
            xml(symbol(&glyph.label))
        )?;
    }
    for proc in drawing.procedures {
        let coords = proc
            .points
            .iter()
            .map(|[x, y]| format!("{x},{y}"))
            .collect::<Vec<_>>()
            .join(" ");
        write!(
            output,
            r#"<polyline points="{coords}" stroke="{color}" stroke-width=".045" fill="none"/>"#
        )?;
    }
    output.push_str("</g>");
    Ok(output)
}

fn preview_text(text: &str, at: Point, size: f32, font: &str, color: &str, width: f32) -> String {
    let [x, y] = at;
    let maximum = (width / (size * 0.5)).floor().max(1.0) as usize;
    let mut out = format!(
        r#"<text x="{x}" y="{}" font-size="{size}" font-family="{},sans-serif" fill="{color}">"#,
        y + size,
        xml(font)
    );
    for (i, line) in text
        .split('\n')
        .flat_map(|line| {
            let mut wrapped = vec![String::new()];
            for word in line.split_whitespace() {
                let last = wrapped.last_mut().unwrap();
                if !last.is_empty() && last.chars().count() + 1 + word.chars().count() > maximum {
                    wrapped.push(word.into());
                } else {
                    if !last.is_empty() {
                        last.push(' ');
                    }
                    last.push_str(word);
                }
            }
            wrapped
        })
        .enumerate()
    {
        write!(
            out,
            r#"<tspan x="{x}" dy="{}">{}</tspan>"#,
            if i == 0 { 0.0 } else { size * 1.25 },
            xml(&line)
        )
        .unwrap();
    }
    out.push_str("</text>");
    out
}

fn styled_text<'a>(key: &Keyed<'a>, rich: Node<'a>, fallback_size: f32) -> (f32, String, String) {
    let range = key
        .get(rich, "attributedString")
        .and_then(|a| key.get(a, "subRangesKey"))
        .and_then(|a| key.array(a).first().copied());
    let font = range.and_then(|r| key.get(r, "subRangeFontKey"));
    let size = font
        .and_then(|f| key.get(f, "NSFontSizeAttribute"))
        .and_then(Node::real)
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(fallback_size, |v| v as f32);
    let name = font
        .and_then(|f| key.get(f, "NSFontNameAttribute"))
        .and_then(Node::string)
        .unwrap_or("Helvetica Neue")
        .to_string();
    let fill = range
        .and_then(|r| key.get(r, "subRangeColorCrossPlatformKey"))
        .and_then(Node::string)
        .and_then(cross_color)
        .unwrap_or("black".into());
    (size, name, fill)
}

fn cross_color(value: &str) -> Option<String> {
    let parts = value
        .split(',')
        .map(|x| x.parse::<f32>().ok())
        .collect::<Option<Vec<_>>>()?;
    let v: [f32; 4] = parts.try_into().ok()?;
    v.iter()
        .all(|x| x.is_finite())
        .then(|| color(v.map(|x| x.clamp(0.0, 1.0))))
}

struct Item {
    min_y: f32,
    max_y: f32,
    svg: String,
}

impl Item {
    fn new(svg: String, min_y: f32, max_y: f32) -> Self {
        Self { svg, min_y, max_y }
    }
    fn stroke(s: &Stroke) -> Self {
        let p = s.width.unwrap_or(1.6);
        let min = s.points.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max = s
            .points
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        Self::new(stroke_svg(s), min - p, max + p)
    }
}

enum MediaContent {
    Rendered(String),
    Image(String),
}
struct MediaPreview {
    content: MediaContent,
    at: Point,
    size: Point,
    rotation: f32,
    z: i64,
}

pub fn view(input: &Path, out: &Path) -> Result<serde_json::Value> {
    let mut note = Note::open(input)?;
    let (mut pages, title, mut items, mut overlay, mut warnings) = {
        let key = Keyed::open(&note.session)?;
        let rich = key.rich_text().context("missing note content")?;
        let pages = pages(&key);
        let title = key
            .get(key.root, "name")
            .and_then(|x| key.string(x))
            .unwrap_or("Notability note")
            .to_owned();
        let mut warnings = BTreeSet::new();
        let mut items = Vec::new();
        if let Some(body) = key.text(rich).filter(|t| !t.trim().is_empty()) {
            let (size, font, fill) = styled_text(&key, rich, 12.0);
            // Continuous base text has page-level flow. Positioned boxes use their own geometry.
            let rendered =
                preview_text(body, [20., 24.], size, &font, &fill, pages[0].width - 40.0);
            items.push(Item::new(rendered, 0.0, f32::INFINITY));
            warnings.insert("Base text wrapping and mixed-font runs are approximate".into());
        }
        if let Some(spatial) = archive::root_spatial(&key, rich) {
            let mut order = BTreeMap::new();
            if let Some(packed) = key
                .get(spatial, "shapes")
                .and_then(Node::data)
                .filter(|s| !s.is_empty())
            {
                let shapes = Tree::parse(packed)?;
                let root = shapes.root();
                if let (Some(indices), Some(kinds), Some(shapes)) =
                    (root.get("indices"), root.get("kinds"), root.get("shapes"))
                {
                    for ((index, kind), shape) in
                        indices.items().zip(kinds.items()).zip(shapes.items())
                    {
                        let Some(kind) = kind.string() else {
                            continue;
                        };
                        if let (Some(i), Some(svg), Some(rect)) =
                            (index.int(), shape_svg(shape, kind), shape.get("rect"))
                        {
                            let y = rect.at(0).and_then(pair).map_or(0.0, |p| p[1]);
                            let h = rect.at(1).and_then(pair).map_or(f32::INFINITY, |p| p[1]);
                            order.insert(i, Item::new(svg, y - 2.0, y + h + 2.0));
                        } else {
                            warnings.insert(format!("Unsupported shape geometry ({kind})"));
                        }
                    }
                }
            }
            let mut i = 0;
            for stroke in archive::strokes(&key, spatial, 0)? {
                while order.contains_key(&i) {
                    i += 1;
                }
                order.insert(i, Item::stroke(&stroke));
                i += 1;
            }
            items.extend(order.into_values());
        }
        let mut overlay = Vec::new();
        if let Some(list) = key.get(rich, "mediaObjects") {
            for node in key.array(list) {
                let class = key.class(node).unwrap_or("unknown");
                let text_key = |k| key.get(node, k).and_then(|v| key.string(v));
                let Some(at) = text_key("documentContentOrigin")
                    .or_else(|| text_key("documentOrigin"))
                    .and_then(coord)
                else {
                    warnings.insert(format!("Missing placement for {class}"));
                    continue;
                };
                let size = text_key("unscaledContentSize")
                    .and_then(coord)
                    .unwrap_or([100.0, 30.0]);
                let font_size = key
                    .get(node, "captionFontSize")
                    .and_then(Node::real)
                    .unwrap_or(16.0) as f32;
                let rotation = key
                    .get(node, "rotationDegrees")
                    .and_then(Node::real)
                    .unwrap_or(0.0) as f32;
                let z = key.get(node, "zIndex").and_then(Node::int).unwrap_or(0);
                let content = match class {
                    "TextBlockMediaObject" => {
                        let Some(store) = key.get(node, "textStore") else {
                            continue;
                        };
                        let (font_size, font, fill) = styled_text(&key, store, font_size);
                        MediaContent::Rendered(preview_text(
                            key.text(store).unwrap_or(""),
                            at,
                            font_size,
                            &font,
                            &fill,
                            size[0],
                        ))
                    }
                    "Notability.MathMediaObject" => {
                        let latex = text_key("latex").unwrap_or("");
                        let fill = key
                            .get(node, "color")
                            .map(|c| {
                                color(["UIRed", "UIGreen", "UIBlue", "UIAlpha"].map(|component| {
                                    key.get(c, component)
                                        .and_then(Node::real)
                                        .unwrap_or(if component == "UIAlpha" { 1.0 } else { 0.0 })
                                        as f32
                                }))
                            })
                            .unwrap_or("black".into());
                        MediaContent::Rendered(
                            math_svg(latex, at, font_size, &fill).unwrap_or_else(|_| {
                                warnings.insert(
                                    "Some equations exceed the preview renderer's LaTeX syntax"
                                        .into(),
                                );
                                preview_text(latex, at, font_size, "serif", &fill, size[0])
                            }),
                        )
                    }
                    "ImageMediaObject" => {
                        let path = key
                            .get(node, "figure")
                            .and_then(|f| key.get(f, "FigureBackgroundObjectKey"))
                            .and_then(|f| key.get(f, "kImageObjectSnapshotKey"))
                            .and_then(|s| key.get(s, "relativePath"))
                            .and_then(|path| key.string(path));
                        let Some(path) = path else {
                            warnings.insert("Missing image asset reference".into());
                            continue;
                        };
                        MediaContent::Image(path.to_string())
                    }
                    _ => {
                        warnings.insert(format!("Unsupported media class ({class})"));
                        continue;
                    }
                };
                overlay.push(MediaPreview {
                    content,
                    at,
                    size,
                    rotation,
                    z,
                });
            }
        }
        (pages, title, items, overlay, warnings)
    };

    let members = note.member_names();
    let (paper_width, paper_height) = (pages[0].width, pages[0].height);
    let mut top = 0.0;
    let mut backgrounds = Vec::new();
    let mut cached = None::<(String, Vec<u8>)>;
    for page in &mut pages {
        page.top = top;
        let mut background = None;
        if let Some((name, number)) = &page.pdf {
            let decorated = format!("PDFs/{name}");
            let member = if members.contains(&decorated) {
                decorated
            } else {
                name.to_string()
            };
            let raster = (|| -> Result<Vec<u8>> {
                if cached.as_ref().is_none_or(|(n, _)| *n != member) {
                    cached = Some((member.clone(), note.member(&member)?));
                }
                pdf_raster(&cached.as_ref().unwrap().1, *number)
            })();
            match raster {
                Ok(bytes) => {
                    if let Some(aspect) = png_aspect(&bytes) {
                        page.height = pdf_height(page.width, page.height, aspect);
                    }
                    background = image_markup(&bytes, [0.0, page.top], [page.width, page.height]);
                }
                Err(error) => {
                    warnings.insert(format!(
                        "PDF page {number} could not be rendered ({error:#})"
                    ));
                }
            }
        }
        top += page.height;
        backgrounds.push(background);
    }
    overlay.sort_by_key(|m| m.z);
    for media in overlay {
        let rendered = match media.content {
            MediaContent::Rendered(svg) => Some(svg),
            MediaContent::Image(path) => {
                let decorated = format!("Images/{path}");
                let name = if members.contains(&path) {
                    path
                } else {
                    decorated
                };
                note.member(&name)
                    .ok()
                    .and_then(|bytes| image_markup(&bytes, media.at, media.size))
            }
        };
        if let Some(mut svg) = rendered {
            let [x, y] = media.at;
            let [w, h] = media.size;
            if media.rotation != 0.0 {
                svg = format!(
                    r#"<g transform="rotate({} {} {})">{svg}</g>"#,
                    media.rotation,
                    x + w * 0.5,
                    y + h * 0.5
                );
            }
            let padding = if media.rotation == 0.0 {
                4.0
            } else {
                w.hypot(h)
            };
            items.push(Item::new(svg, y - padding, y + h + padding));
        } else {
            warnings.insert("An image asset was missing or used an unsupported encoding".into());
        }
    }

    let content_bottom = items
        .iter()
        .map(|item| item.max_y)
        .filter(|y| y.is_finite())
        .fold(top, f32::max);
    let inferred_pages = if content_bottom > top + 12.0 {
        let needed = ((content_bottom - top) / paper_height).ceil() as usize;
        let inferred = needed.min(256);
        for _ in 0..inferred {
            pages.push(Page {
                width: paper_width,
                height: paper_height,
                top,
                pdf: None,
            });
            backgrounds.push(None);
            top += paper_height;
        }
        warnings.insert(format!(
            "Added {inferred} preview pages for ink or media beyond the stored page layout"
        ));
        if inferred < needed {
            warnings.insert("Preview reached its inferred page limit".into());
        }
        inferred
    } else {
        0
    };

    fs::create_dir(out).with_context(|| format!("create new view directory {}", out.display()))?;
    let mut html = format!(
        r#"<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{}</title><style>body{{background:#eee;margin:1rem;font:16px system-ui}}main{{max-width:56rem;margin:auto}}figure{{margin:1rem 0}}img{{display:block;width:100%;height:auto;background:white}}figcaption{{margin:.25rem 0}}</style><main><h1>{}</h1>"#,
        xml(&title),
        xml(&title)
    );
    for (i, (page, background)) in pages.iter().zip(backgrounds).enumerate() {
        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 {} {} {}"><rect x="0" y="{}" width="{}" height="{}" fill="white"/>"#,
            page.width,
            page.height,
            page.top,
            page.width,
            page.height,
            page.top,
            page.width,
            page.height
        );
        if let Some(img) = background {
            svg.push_str(&img);
        }
        for item in &items {
            if item.max_y >= page.top && item.min_y <= page.top + page.height {
                svg.push_str(&item.svg);
            }
        }
        svg.push_str("</svg>");
        let file = format!("page-{:04}.svg", i + 1);
        fs::write(out.join(&file), svg)?;
        write!(
            html,
            r#"<figure><a href="{file}"><img loading="lazy" src="{file}" alt="Page {}"></a><figcaption>Page {}</figcaption></figure>"#,
            i + 1,
            i + 1
        )?;
    }
    html.push_str("</main></html>");
    fs::write(out.join("index.html"), html)?;
    let report = serde_json::json!({"title":title,"pages":pages,"inferred_pages":inferred_pages,"warnings":warnings,"index":out.join("index.html")});
    ink_corpus::save(&out.join("manifest.json"), &report)?;
    Ok(report)
}
