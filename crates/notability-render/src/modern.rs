use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail, ensure};

use crate::{archive::Bundle, legacy::ellipse, scene::*};

#[derive(Clone, Copy)]
struct Table<'a> {
    bytes: &'a [u8],
    at: usize,
    vtable: usize,
    slots: usize,
    len: usize,
}

fn get(bytes: &[u8], offset: usize, size: usize) -> Result<&[u8]> {
    bytes
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .context("Invalid FlatBuffers offset")?,
        )
        .context("Truncated FlatBuffers data")
}

fn integer(bytes: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(get(bytes, at, 4)?.try_into()?))
}

fn short(bytes: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(get(bytes, at, 2)?.try_into()?))
}

fn float(bytes: &[u8], at: usize) -> Result<f64> {
    let result = f64::from(f32::from_bits(integer(bytes, at)?));
    ensure!(result.is_finite(), "Invalid FlatBuffers coordinate");
    Ok(result)
}

fn pair(bytes: &[u8], at: usize) -> Result<Point> {
    Ok([float(bytes, at)?, float(bytes, at + 4)?])
}

fn refer(bytes: &[u8], at: usize) -> Result<usize> {
    let jump = integer(bytes, at)? as usize;
    ensure!(jump >= 4, "Invalid FlatBuffers reference");
    at.checked_add(jump)
        .filter(|at| *at < bytes.len())
        .context("Invalid FlatBuffers reference target")
}

impl<'a> Table<'a> {
    fn new(bytes: &'a [u8], at: usize) -> Result<Self> {
        let jump = i32::from_le_bytes(get(bytes, at, 4)?.try_into()?) as isize;
        let vtable = at
            .checked_add_signed(-jump)
            .context("Invalid FlatBuffers table")?;
        let length = usize::from(short(bytes, vtable)?);
        let len = usize::from(short(bytes, vtable + 2)?);
        ensure!(
            length >= 4 && length.is_multiple_of(2) && len >= 4,
            "Invalid FlatBuffers table header"
        );
        get(bytes, vtable, length)?;
        get(bytes, at, len)?;
        Ok(Self {
            bytes,
            at,
            vtable,
            slots: (length - 4) / 2,
            len,
        })
    }

    fn slot(self, field: usize) -> Option<usize> {
        if field >= self.slots {
            return None;
        }
        let offset = usize::from(short(self.bytes, self.vtable + 4 + field * 2).ok()?);
        (4..self.len).contains(&offset).then_some(self.at + offset)
    }

    fn required(self, field: usize) -> Result<usize> {
        self.slot(field)
            .with_context(|| format!("Required FlatBuffers slot {field} is absent"))
    }

    fn field(self, field: usize, size: usize) -> Result<&'a [u8]> {
        let pos = self.required(field)?;
        ensure!(
            size <= self.at + self.len - pos,
            "FlatBuffers field extends outside its table"
        );
        get(self.bytes, pos, size)
    }

    fn table(self, field: usize) -> Result<Self> {
        self.field(field, 4)?;
        Self::new(self.bytes, refer(self.bytes, self.required(field)?)?)
    }

    fn byte(self, field: usize, default: u8) -> u8 {
        self.slot(field).map_or(default, |at| self.bytes[at])
    }

    fn float(self, field: usize, default: f64) -> Result<f64> {
        if let Some(at) = self.slot(field) {
            self.field(field, 4)?;
            float(self.bytes, at)
        } else {
            Ok(default)
        }
    }

    fn pair(self, field: usize, default: Point) -> Result<Point> {
        if let Some(at) = self.slot(field) {
            self.field(field, 8)?;
            pair(self.bytes, at)
        } else {
            Ok(default)
        }
    }

    fn vector(self, field: usize, stride: usize) -> Result<&'a [u8]> {
        self.field(field, 4)?;
        let at = refer(self.bytes, self.required(field)?)?;
        let count = integer(self.bytes, at)? as usize;
        get(
            self.bytes,
            at + 4,
            count
                .checked_mul(stride)
                .context("Invalid FlatBuffers vector length")?,
        )
    }

    fn string(self, field: usize) -> Result<&'a str> {
        let string = self.vector(field, 1)?;
        Ok(std::str::from_utf8(string)?)
    }

    fn color(self, field: usize, default: Color) -> Result<Color> {
        if self.slot(field).is_none() {
            return Ok(default);
        }
        Ok(rgba(self.field(field, 4)?))
    }

    fn page(self, field: usize) -> Result<usize> {
        if self.slot(field).is_none() {
            return Ok(0);
        }
        let raw = self.field(field, 12)?;
        let page = integer(raw, 8)? as usize;
        ensure!(page < 1000, "Invalid NTB page reference");
        Ok(page)
    }
}

fn half(raw: u16) -> Result<f64> {
    let sign = if raw & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((raw >> 10) & 31);
    let mantissa = f64::from(raw & 1023) / 1024.0;
    ensure!(exponent != 31, "Nonfinite NTB point");
    Ok(sign
        * if exponent == 0 {
            mantissa * 2_f64.powi(-14)
        } else {
            (1.0 + mantissa) * 2_f64.powi(exponent - 15)
        })
}

fn position(origin: Point, scale: f64, angle: f64, [x, y]: Point) -> Point {
    let (sin, cos) = angle.sin_cos();
    [
        origin[0] + scale * (cos * x - sin * y),
        origin[1] + scale * (sin * x + cos * y),
    ]
}

fn dashes(kind: u8, width: f64) -> Vec<f64> {
    match kind {
        2 => vec![width * 4.0, width * 3.0],
        3 => vec![width * 0.1, width * 3.0],
        _ => Vec::new(),
    }
}

fn paths(data: &[u8], transform: impl Fn(Point) -> Point) -> Result<Vec<(Point, Vec<Segment>)>> {
    let header = get(data, 0, 8)?;
    let format = header[0];
    let code = header[3];
    ensure!(
        matches!(format, 0 | 1) && matches!(code, 3 | 7),
        "Unknown NTB ink encoding {format}/{code}"
    );
    let count = usize::from(short(header, 1)?);
    ensure!(count > 0, "NTB ink contains no points");
    let origin = transform([0.0, 0.0]);
    if count == 1 {
        return Ok(vec![(origin, Vec::new())]);
    }
    let coordinate_size = if format == 0 { 2 } else { 4 };
    let mut offset = if format == 0 { 8 } else { 12 };
    let cubic = code == 3;
    let read_point = |bytes: &[u8], at: usize| -> Result<Point> {
        let raw = if format == 0 {
            [half(short(bytes, at)?)?, half(short(bytes, at + 2)?)?]
        } else {
            pair(bytes, at)?
        };
        Ok(transform(raw))
    };
    let mut fragments = Vec::new();
    let mut start = origin;
    let mut segments = Vec::new();
    for _ in 1..count {
        let prefix = if cubic { 7 } else { 1 };
        let header = get(data, offset, prefix)?;
        let command = header[prefix - 1];
        let move_to = command == if cubic { 3 } else { 7 };
        ensure!(
            move_to || command == if cubic { 0 } else { 6 },
            "Unrecognized NTB path command {command}"
        );
        let point_count = if cubic && !move_to { 3 } else { 1 };
        let record_size = prefix + point_count * 2 * coordinate_size;
        let record = get(data, offset, record_size)?;
        offset += record_size;

        let end = read_point(record, record_size - 2 * coordinate_size)?;
        if move_to {
            if !segments.is_empty() {
                fragments.push((start, std::mem::take(&mut segments)));
            }
            start = end;
            continue;
        }
        let controls = if cubic {
            Some([
                read_point(record, prefix)?,
                read_point(record, prefix + 2 * coordinate_size)?,
            ])
        } else {
            None
        };
        let weight = if cubic { half(short(record, 0)?)? } else { 1.0 };
        segments.push(Segment {
            end,
            controls,
            weight: if (0.01..=40.0).contains(&weight) {
                weight
            } else {
                1.0
            },
            opacity: if cubic {
                f64::from(record[4]) / 255.0
            } else {
                1.0
            },
        });
    }
    ensure!(
        if cubic {
            data.len() - offset <= 7
        } else {
            data.len() == offset
        },
        "Unexpected trailing NTB ink data"
    );
    if !segments.is_empty() {
        fragments.push((start, segments));
    }
    Ok(fragments)
}

fn stroke(payload: Table<'_>) -> Result<(usize, Vec<Mark>)> {
    let page = payload.page(0)?;
    let origin = payload.pair(1, [0.0, 0.0])?;
    let angle = payload.float(2, 0.0)?;
    let scale = payload.float(3, 1.0)?.abs();
    let tool = payload.byte(4, 0);
    let color = payload.color(7, BLACK)?;
    let width = payload.float(8, 1.0)? * scale;
    ensure!(
        (0.001..=1000.0).contains(&width),
        "Invalid NTB stroke width"
    );
    let dash = dashes(payload.byte(10, 0), width);
    let shape = paths(payload.vector(9, 1)?, |p| position(origin, scale, angle, p))?;
    Ok((
        page,
        shape
            .into_iter()
            .map(|(start, segments)| Mark::Ink {
                native_curve_index: None,
                start,
                segments,
                width,
                color,
                dash: dash.clone(),
                highlight: tool == 2,
                fill: None,
            })
            .collect(),
    ))
}

fn shape(payload: Table<'_>) -> Result<(usize, Mark)> {
    let page = payload.page(0)?;
    let origin = payload.pair(1, [0.0, 0.0])?;
    let angle = payload.float(14, payload.float(2, 0.0)?)?;
    let geometry = payload.table(5)?;
    let kind = payload.byte(4, 0);
    let paint = payload.color(9, BLACK)?;
    let width = payload.float(10, 1.0)?;
    ensure!((0.001..=1000.0).contains(&width), "Invalid NTB shape width");
    let fill = if payload.slot(8).is_some() {
        Some(payload.color(8, paint)?)
    } else {
        None
    };
    let (start, mut segments) = if kind == 2 {
        let data = geometry.vector(0, 8)?;
        ensure!((16..=8192).contains(&data.len()), "Invalid NTB polygon");
        let points = (0..data.len())
            .step_by(8)
            .map(|i| pair(data, i))
            .collect::<Result<Vec<_>>>()?;
        let mut ends = points[1..].to_vec();
        if ends.last() != points.first() {
            ends.push(points[0]);
        }
        (
            points[0],
            ends.into_iter()
                .map(|end| Segment {
                    end,
                    controls: None,
                    weight: 1.0,
                    opacity: 1.0,
                })
                .collect(),
        )
    } else {
        let size = geometry.pair(1, [0.0, 0.0])?;
        if kind == 3 && size[0] > 0.0 && size[1] > 0.0 {
            ellipse([0.0, 0.0, size[0], size[1]])
        } else {
            ensure!(kind == 1, "Unsupported NTB shape geometry {kind}");
            let end = geometry.pair(3, size)?;
            let control = size;
            let controls = geometry
                .slot(1)
                .filter(|_| geometry.slot(3).is_some())
                .map(|_| {
                    [
                        [control[0] * (2.0 / 3.0), control[1] * (2.0 / 3.0)],
                        [
                            (end[0] + 2.0 * control[0]) / 3.0,
                            (end[1] + 2.0 * control[1]) / 3.0,
                        ],
                    ]
                });
            (
                [0.0, 0.0],
                vec![Segment {
                    end,
                    controls,
                    weight: 1.0,
                    opacity: 1.0,
                }],
            )
        }
    };
    let transform = |p| position(origin, 1.0, angle, p);
    for segment in &mut segments {
        segment.end = transform(segment.end);
        segment.controls = segment.controls.map(|controls| controls.map(transform));
    }
    Ok((
        page,
        Mark::Ink {
            native_curve_index: None,
            start: transform(start),
            segments,
            width,
            color: paint,
            fill,
            dash: dashes(payload.byte(7, 0), width),
            highlight: payload.byte(6, 0) == 2,
        },
    ))
}

#[derive(Default)]
struct TextBox {
    page: usize,
    rect: Rect,
    rotation: f64,
    fill: Option<Color>,
}

fn media(bundle: &mut Bundle, data: Table<'_>) -> Result<Option<(usize, Mark)>> {
    let kind = data.byte(0, 0);
    if kind == 0 {
        return Ok(None);
    }
    ensure!(kind == 1, "Unknown NTB media kind {kind}");
    let page = data.page(2)?;
    let [x, y] = data.pair(3, [0.0, 0.0])?;
    let [w, h] = data.pair(6, [0.0, 0.0])?;
    ensure!(w > 0.0 && h > 0.0, "Invalid NTB image size");
    let image = data.table(10)?;
    let reference = image.table(0)?;
    let digest = reference.field(0, 64)?;
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let prefix = format!("assets/{hex}.");
    let name = bundle
        .names()
        .find(|name| name.starts_with(&prefix))
        .context("Missing NTB image asset")?
        .to_owned();
    let path = bundle.extract(&name)?;
    let crop = if let Some(index) = data.slot(11) {
        let crop: [f64; 4] =
            std::array::from_fn(|n| float(data.bytes, index + n * 4).unwrap_or(f64::NAN));
        if crop.iter().all(|n| n.is_finite()) && crop[2] > 0.0 && crop[3] > 0.0 {
            let [logical_width, logical_height] = image.pair(1, [0.0, 0.0])?;
            ensure!(
                logical_width > 0.0 && logical_height > 0.0,
                "Invalid NTB image crop dimensions"
            );
            // Quartz scales fractions into the source image's true pixel dimensions.
            Some([
                crop[0] / logical_width,
                crop[1] / logical_height,
                crop[2] / logical_width,
                crop[3] / logical_height,
            ])
        } else {
            None
        }
    } else {
        None
    };
    Ok(Some((
        page,
        Mark::Image {
            path,
            rect: [x, y, w, h],
            crop,
            rotation: data.float(4, 0.0)?,
            normalized_crop: true,
        },
    )))
}

fn coordinate(payload: Table<'_>, field: usize) -> Result<(u32, usize)> {
    let raw = payload.field(field, 12)?;
    Ok((integer(raw, 4)?, integer(raw, 8)? as usize))
}

struct StyleRange {
    start: (u32, usize),
    end: (u32, usize),
    style: TextRun,
}

fn style(payload: Table<'_>) -> Result<StyleRange> {
    let start = coordinate(payload, 0)?;
    let end = coordinate(payload, 1)?;
    let font = payload
        .table(7)
        .ok()
        .and_then(|table| table.string(0).ok())
        .map(str::to_owned);
    let size = payload
        .table(8)
        .ok()
        .and_then(|table| table.float(0, 14.0).ok());
    let color = payload
        .table(9)
        .ok()
        .and_then(|table| table.color(0, BLACK).ok());
    let underline = payload.table(5).is_ok_and(|table| table.byte(0, 0) != 0);
    let strike = payload.table(6).is_ok_and(|table| table.byte(0, 0) != 0);
    Ok(StyleRange {
        start,
        end,
        style: TextRun {
            range: [0; 2],
            font,
            size,
            color,
            underline,
            strike,
            baseline: None,
        },
    })
}

fn style_runs(
    text_id: u32,
    text_len: usize,
    ranges: &[StyleRange],
    anchors: &BTreeMap<u32, (u32, usize)>,
) -> Vec<TextRun> {
    let resolve = |(id, offset): (u32, usize)| {
        if id == 0 {
            return Some((text_id, offset));
        }
        if let Some(&(source, base)) = anchors.get(&id) {
            return Some((source, base.saturating_add(offset)));
        }
        Some((id, offset))
    };
    ranges
        .iter()
        .filter_map(|range| {
            let (start_id, start) = resolve(range.start)?;
            let (end_id, end) = resolve(range.end)?;
            if start_id != text_id || end_id != text_id || start >= end || start >= text_len {
                return None;
            }
            let mut style = range.style.clone();
            style.range = [start, end.min(text_len) - start];
            Some(style)
        })
        .collect()
}

pub(crate) fn decode(bundle: &mut Bundle) -> Result<Scene> {
    let version = bundle.read("version")?;
    ensure!(
        matches!(version.as_slice(), [1] | [b'1']),
        "Unsupported NTB container version"
    );
    let bytes = bundle.read("noteBundle")?;
    let root = Table::new(&bytes, integer(&bytes, 0)? as usize)?;
    ensure!(
        matches!(short(root.field(7, 2)?, 0)?, 12 | 17),
        "Unsupported NTB event schema version"
    );
    let vector = root.vector(6, 4)?;
    ensure!(vector.len() <= 4 * 200_000, "Too many NTB document events");
    let vector_at = refer(&bytes, root.required(6)?)? + 4;
    let mut size = [612.0, 792.0];
    let mut font = "Helvetica".to_owned();
    let mut font_size = 14.0;
    let mut margins = [36.0; 4];
    let mut page_count = 1;
    let mut paper_rule = "plain";
    let mut content = BTreeMap::<usize, Vec<Mark>>::new();
    let mut boxes = BTreeMap::<u32, TextBox>::new();
    let mut texts = Vec::<(u32, u32, String)>::new();
    let mut styles = Vec::new();
    let mut anchors = BTreeMap::new();
    let mut ids = BTreeSet::new();
    let mut has_document = false;
    for index in 0..vector.len() / 4 {
        let event = Table::new(&bytes, refer(&bytes, vector_at + 4 * index)?)?;
        let id = integer(event.field(0, 8)?, 4)?;
        ensure!(ids.insert(id), "Duplicate NTB event ID {id}");
        let kind = event.byte(4, 0);
        let payload = event
            .table(5)
            .with_context(|| format!("Read NTB event type {kind}"))?;
        match kind {
            1 => {
                let attributes = payload.table(1)?.table(0)?;
                size = attributes.pair(3, size)?;
                if let Some(at) = attributes.slot(4) {
                    for (i, margin) in margins.iter_mut().enumerate() {
                        *margin = float(&bytes, at + i * 4)?;
                    }
                }
                if let Ok(value) = payload.string(4) {
                    font = value.to_owned();
                }
                font_size = payload.float(5, font_size)?;
                if let Ok(style) = attributes.table(0) {
                    paper_rule = match style.byte(0, 0) {
                        0 => "plain",
                        1 => "ruled",
                        2 => "grid",
                        3 => "dots",
                        _ => bail!("Unsupported NTB paper style"),
                    };
                }
                has_document = true;
            }
            3 => {
                if payload.slot(0).is_some() {
                    page_count = page_count.max(payload.page(0)? + 1);
                }
            }
            7 => {
                if payload.slot(0).is_some() {
                    anchors.insert(id, coordinate(payload, 0)?);
                }
            }
            13 | 20 => {}
            8 => {
                let parent = if payload.slot(0).is_some() {
                    integer(payload.field(0, 8)?, 4)?
                } else {
                    0
                };
                texts.push((id, parent, payload.string(1)?.to_owned()));
            }
            12 => {
                styles.push(style(payload)?);
            }
            15 => {
                let (page, marks) =
                    stroke(payload).with_context(|| format!("Decode NTB ink event {id}"))?;
                page_count = page_count.max(page + 1);
                content.entry(page).or_default().extend(marks);
            }
            18 => {
                let (page, mark) =
                    shape(payload).with_context(|| format!("Decode NTB shape event {id}"))?;
                page_count = page_count.max(page + 1);
                content.entry(page).or_default().push(mark);
            }
            22 => {
                if let Some((page, mark)) = media(bundle, payload)? {
                    page_count = page_count.max(page + 1);
                    content.entry(page).or_default().push(mark);
                } else {
                    let page = payload.page(2)?;
                    let [x, y] = payload.pair(3, [0.0, 0.0])?;
                    let [w, h] = payload.pair(6, [0.0, 0.0])?;
                    let fill = payload
                        .table(15)
                        .ok()
                        .and_then(|style| style.color(4, WHITE).ok());
                    ensure!(w > 0.0 && h > 0.0, "Invalid NTB text box size");
                    page_count = page_count.max(page + 1);
                    boxes.insert(
                        id,
                        TextBox {
                            page,
                            rect: [x, y, w, h],
                            rotation: payload.float(4, 0.0)?,
                            fill,
                        },
                    );
                }
            }
            _ => bail!("Unsupported NTB document event {kind} (event {id})"),
        }
    }
    ensure!(has_document, "NTB bundle does not declare a document");
    let pdfs: Vec<_> = bundle
        .names()
        .filter(|name| name.starts_with("assets/") && name.to_ascii_lowercase().ends_with(".pdf"))
        .map(str::to_owned)
        .collect();
    ensure!(
        pdfs.len() <= 1,
        "NTB bundle uses multiple source PDFs and its page mapping is ambiguous"
    );
    let background = pdfs.first().map(|name| bundle.extract(name)).transpose()?;
    let pdf_count = background
        .as_deref()
        .map(pdf_pages)
        .transpose()?
        .unwrap_or(0);
    page_count = page_count.max(pdf_count);
    let mut flows = Vec::new();
    for (id, parent, text) in texts {
        let runs = style_runs(id, text.encode_utf16().count(), &styles, &anchors);
        let (page, rect, rotation, fill) = if parent == 0 {
            (
                None,
                [
                    margins[0],
                    margins[1],
                    size[0] - margins[0] - margins[2],
                    size[1] - margins[1] - margins[3],
                ],
                0.0,
                None,
            )
        } else {
            let bx = boxes
                .get_mut(&parent)
                .context("NTB text refers to an unresolved text box")?;
            (Some(bx.page), bx.rect, bx.rotation, bx.fill.take())
        };
        let mark = Mark::Text {
            rect,
            rotation,
            text,
            fill,
            font: font.clone(),
            size: font_size,
            color: BLACK,
            runs,
            start: 0,
        };
        if let Some(page) = page {
            content.entry(page).or_default().insert(0, mark);
        } else {
            flows.push(mark);
        }
    }
    for item in boxes.values() {
        if let Some(fill) = item.fill {
            content.entry(item.page).or_default().insert(
                0,
                Mark::Text {
                    rect: item.rect,
                    rotation: item.rotation,
                    text: String::new(),
                    fill: Some(fill),
                    font: font.clone(),
                    size: font_size,
                    color: BLACK,
                    runs: vec![],
                    start: 0,
                },
            );
        }
    }
    ensure!(
        flows.len() <= 1,
        "NTB document has multiple unresolved main text streams"
    );
    let flow = flows.pop();
    let text_size = flow.as_ref().map(text_length).unwrap_or_default();
    let mut text_start = 0;
    let mut pages = Vec::new();
    for index in 0..1000 {
        if index >= page_count && text_start >= text_size {
            break;
        }
        let mut page = Page::new(size)?;
        page.rule = paper_rule;
        if index < pdf_count
            && let Some(path) = background.clone()
        {
            page.background = Some(Background {
                path,
                page: index + 1,
            });
        }
        if text_start < text_size
            && let Some(mut mark) = flow.clone()
        {
            if let Mark::Text { start, .. } = &mut mark {
                *start = text_start;
            }
            text_start += text_visible(&mark)?;
            page.marks.push(mark);
        }
        page.marks
            .extend(content.remove(&index).unwrap_or_default());
        pages.push(page);
    }
    ensure!(
        pages.len() >= page_count && text_start >= text_size,
        "NTB note exceeds 1,000 pages"
    );
    Ok(Scene { pages })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_move_starts_new_fragment() {
        let mut bytes = vec![0, 4, 0, 3, 0, 0, 0, 0];
        let point = |bytes: &mut Vec<u8>, x: u16| {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&0_u16.to_le_bytes());
        };
        for (command, end) in [(0, 0x3c00), (3, 0x4400), (0, 0x4600)] {
            // A nonzero pencil attribute next to the path opcode is valid.
            bytes.extend_from_slice(&[0, 0x3c, 0, 0x3c, 128, 0x27, command]);
            if command == 0 {
                point(&mut bytes, 0);
                point(&mut bytes, end);
            }
            point(&mut bytes, end);
        }
        bytes.extend_from_slice(&[0; 6]);
        let parsed = paths(&bytes, |p| p).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, [0.0, 0.0]);
        assert_eq!(parsed[0].1[0].end, [1.0, 0.0]);
        assert_eq!(parsed[1].0, [4.0, 0.0]);
        assert_eq!(parsed[1].1[0].end, [6.0, 0.0]);
        assert!((parsed[1].1[0].opacity - 0.502).abs() < 0.001);
        bytes.truncate(100.min(bytes.len() - 10));
        assert!(paths(&bytes, |p| p).is_err());
    }
}
