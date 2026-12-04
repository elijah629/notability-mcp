use std::{collections::BTreeMap, io::Cursor};

use anyhow::{Context, Result, bail, ensure};
use plist::Value;

use crate::{archive::Bundle, scene::*};

pub(crate) struct Keyed {
    archive: Value,
}

impl Keyed {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Ok(Self {
            archive: Value::from_reader(Cursor::new(bytes)).context("Decode plist")?,
        })
    }

    pub fn root(&self) -> Result<&Value> {
        let dict = self
            .archive
            .as_dictionary()
            .context("Invalid keyed archive")?;
        let Some(top) = dict.get("$top").and_then(Value::as_dictionary) else {
            return Ok(&self.archive);
        };
        let value = top
            .get("root")
            .or_else(|| top.get("$0"))
            .context("Missing keyed archive root")?;
        self.resolve(value)
            .context("Invalid keyed archive root reference")
    }

    fn resolve<'a>(&'a self, mut value: &'a Value) -> Option<&'a Value> {
        for _ in 0..32 {
            let index = value
                .as_uid()
                .map(|uid| uid.get())
                .or_else(|| value.as_dictionary()?.get("CF$UID")?.as_unsigned_integer());
            match index {
                Some(0) => return None,
                Some(index) => {
                    value = self
                        .archive
                        .as_dictionary()?
                        .get("$objects")?
                        .as_array()?
                        .get(usize::try_from(index).ok()?)?;
                }
                None => return Some(value).filter(|value| value.as_string() != Some("$null")),
            }
        }
        None
    }

    pub fn get<'a>(&'a self, value: &'a Value, key: &str) -> Option<&'a Value> {
        let dict = self.resolve(value)?.as_dictionary()?;
        if let Some(direct) = dict.get(key) {
            return self.resolve(direct);
        }
        if let Some(keys) = dict
            .get("NS.keys")
            .and_then(|keys| self.resolve(keys)?.as_array())
        {
            let index = keys
                .iter()
                .position(|item| self.resolve(item).and_then(Value::as_string) == Some(key));
            return self
                .resolve(dict.get("NS.objects")?)?
                .as_array()?
                .get(index?)
                .and_then(|item| self.resolve(item));
        }
        for index in 0..dict.len() {
            let Some(candidate) = dict.get(&format!("NS.key.{index}")) else {
                break;
            };
            if self.resolve(candidate)?.as_string() == Some(key) {
                return self.resolve(dict.get(&format!("NS.object.{index}"))?);
            }
        }
        None
    }

    fn list<'a>(&'a self, value: &'a Value) -> Vec<&'a Value> {
        let Some(value) = self.resolve(value) else {
            return Vec::new();
        };
        if let Some(items) = value
            .as_array()
            .or_else(|| self.get(value, "NS.objects")?.as_array())
        {
            return items.iter().filter_map(|item| self.resolve(item)).collect();
        }
        (0..)
            .map_while(|index| value.as_dictionary()?.get(&format!("NS.object.{index}")))
            .filter_map(|value| self.resolve(value))
            .collect()
    }

    fn items<'a>(&'a self, value: &'a Value, key: &str) -> Vec<&'a Value> {
        self.get(value, key)
            .map(|items| self.list(items))
            .unwrap_or_default()
    }

    fn string<'a>(&'a self, value: &'a Value, key: &str) -> Option<&'a str> {
        let child = self.get(value, key)?;
        child
            .as_string()
            .or_else(|| self.get(child, "NS.string")?.as_string())
    }

    fn num(&self, value: &Value, key: &str) -> Option<f64> {
        let child = self.get(value, key)?;
        number(child).or_else(|| number(self.get(child, "NS.real")?))
    }

    fn bytes<'a>(&'a self, value: &'a Value, key: &str) -> Option<&'a [u8]> {
        let child = self.get(value, key)?;
        child
            .as_data()
            .or_else(|| self.get(child, "NS.bytes")?.as_data())
    }

    fn class<'a>(&'a self, value: &'a Value) -> Option<&'a str> {
        self.string(self.get(value, "$class")?, "$classname")
    }

    fn scalar_list<const N: usize>(&self, value: &Value, key: &str) -> Option<[f64; N]> {
        let child = self.get(value, key)?;
        let values: Vec<_> = match child.as_string() {
            Some(string) => string
                .split(|ch: char| ch.is_whitespace() || matches!(ch, '{' | '}' | '[' | ']' | ','))
                .filter(|piece| !piece.is_empty())
                .map(str::parse::<f64>)
                .collect::<Result<_, _>>()
                .ok()?,
            None => self
                .list(child)
                .into_iter()
                .map(number)
                .collect::<Option<_>>()?,
        };
        let array: [f64; N] = values.try_into().ok()?;
        array.iter().all(|v| v.is_finite()).then_some(array)
    }
}

fn number(value: &Value) -> Option<f64> {
    value
        .as_real()
        .or_else(|| value.as_signed_integer().map(|n| n as f64))
        .filter(|n| n.is_finite())
}

fn floats(bytes: &[u8]) -> Result<Vec<f64>> {
    ensure!(bytes.len().is_multiple_of(4), "Truncated float array");
    bytes
        .chunks_exact(4)
        .map(|bytes| {
            let value = f64::from(f32::from_le_bytes(bytes.try_into()?));
            ensure!(value.is_finite(), "Nonfinite stroke coordinate");
            Ok(value)
        })
        .collect()
}

fn ints(bytes: &[u8]) -> Result<Vec<usize>> {
    ensure!(bytes.len().is_multiple_of(4), "Truncated integer array");
    bytes
        .chunks_exact(4)
        .map(|chunk| Ok(u32::from_le_bytes(chunk.try_into()?) as usize))
        .collect()
}

fn palette(archive: &Keyed, node: &Value, key: &str) -> Option<Color> {
    let child = archive.get(node, key)?;
    if let Some(bytes) = child.as_data().filter(|bytes| bytes.len() == 4) {
        return Some(rgba(bytes));
    }
    let rgb = archive
        .scalar_list::<4>(node, key)
        .or_else(|| archive.scalar_list::<4>(child, "rgba"))
        .or_else(|| {
            let alpha = archive.num(child, "UIAlpha").unwrap_or(1.0);
            if let Some(white) = archive.num(child, "UIWhite") {
                return Some([white, white, white, alpha]);
            }
            Some([
                archive.num(child, "UIRed")?,
                archive.num(child, "UIGreen")?,
                archive.num(child, "UIBlue")?,
                alpha,
            ])
        })
        .or_else(|| {
            let text = archive.string(child, "NSRGB")?;
            let mut parts = text.split_whitespace().map(str::parse::<f64>);
            Some([
                parts.next()?.ok()?,
                parts.next()?.ok()?,
                parts.next()?.ok()?,
                parts.next().transpose().ok()?.unwrap_or(1.0),
            ])
        })?;
    rgb.iter()
        .all(|value| (0.0..=1.0).contains(value))
        .then_some(rgb)
}

fn ink(a: &Keyed, spatial: &Value, depth: usize) -> Result<Vec<Mark>> {
    ensure!(depth < 12, "Too many nested ink groups");
    let raw = a.bytes(spatial, "curvespoints").unwrap_or_default();
    let points = floats(raw)?;
    ensure!(points.len().is_multiple_of(2), "Invalid handwritten points");
    let counts = ints(a.bytes(spatial, "curvesnumpoints").unwrap_or_default())?;
    let widths = floats(a.bytes(spatial, "curveswidth").unwrap_or_default())?;
    let styles_data = a.bytes(spatial, "curvesstyles").unwrap_or_default();
    let styles = if styles_data.len() == counts.len() * 4 {
        ints(styles_data)?
    } else {
        styles_data.iter().copied().map(usize::from).collect()
    };
    let weights = floats(
        a.bytes(spatial, "curvesfractionalwidths")
            .unwrap_or_default(),
    )?;
    let colors = a.bytes(spatial, "curvescolors").unwrap_or_default();
    let color_stride = if counts.is_empty() {
        0
    } else {
        colors.len() / counts.len()
    };
    ensure!(
        counts.len() == widths.len(),
        "Inconsistent stroke attributes"
    );
    let ids = a.bytes(spatial, "curveUUIDs").unwrap_or_default();
    let mut known_styles = BTreeMap::new();
    let mut style_entries = styles.iter().copied();
    ensure!(
        colors.is_empty()
            || matches!(color_stride, 4 | 12 | 16) && colors.len() == color_stride * counts.len(),
        "Unknown stroke color layout"
    );
    let dash_archive = a
        .bytes(spatial, "dashStyles")
        .map(Keyed::parse)
        .transpose()?;
    let dashboards = dash_archive
        .as_ref()
        .map(|archive| Ok::<_, anyhow::Error>((archive, archive.root()?)))
        .transpose()?;
    let (dash_a, dashes) = if let Some((archive, root)) = dashboards {
        (archive, archive.get(root, "objectPatterns"))
    } else {
        (
            a,
            a.get(spatial, "dashStyles")
                .and_then(|node| a.get(node, "objectPatterns")),
        )
    };
    let mut marks = Vec::with_capacity(counts.len());
    let mut offset = 0_usize;
    let mut anchor = 0_usize;
    let per_point = weights.len() == points.len() / 2;
    for (index, count) in counts.into_iter().enumerate() {
        ensure!(
            count > 0 && count <= points.len().saturating_sub(offset) / 2,
            "Invalid handwritten point count"
        );
        let vertices = &points[offset..offset + 2 * count];
        let point = |i: usize| [vertices[2 * i], vertices[2 * i + 1]];
        let color = match color_stride {
            0 => BLACK,
            4 => rgba(&colors[index * 4..][..4]),
            stride => {
                let rgb = floats(&colors[index * stride..][..stride])?;
                ensure!(
                    rgb.iter().all(|v| (0.0..=1.0).contains(v)),
                    "Invalid handwriting color"
                );
                [rgb[0], rgb[1], rgb[2], *rgb.get(3).unwrap_or(&1.0)]
            }
        };
        let mut style_index = index;
        let tool = if styles.len() == widths.len() {
            styles[index]
        } else if let Some(id) = ids.get(index * 16..(index + 1) * 16) {
            let next = known_styles.len();
            let &(style, source_index) = &*known_styles
                .entry(id)
                .or_insert_with(|| (style_entries.next().unwrap_or(3), next));
            style_index = source_index;
            style
        } else {
            styles.get(index).copied().unwrap_or(3)
        };
        let bezier = count >= 4 && (count - 1).is_multiple_of(3);
        let step = if bezier { 3 } else { 1 };
        let mut segments = Vec::with_capacity((count - 1) / step);
        for start in (0..count - 1).step_by(step) {
            let weight_index = if per_point {
                offset / 2 + start
            } else {
                anchor + start / step
            };
            let weight = weights
                .get(weight_index)
                .copied()
                .filter(|w| (0.01..=40.0).contains(w))
                .unwrap_or(1.0);
            segments.push(Segment {
                end: point(start + step),
                controls: bezier.then(|| [point(start + 1), point(start + 2)]),
                weight,
                opacity: 1.0,
            });
        }
        let dash = dashes
            .and_then(|patterns| dash_a.get(patterns, &style_index.to_string()))
            .map(|node| dash_pattern(dash_a, node))
            .unwrap_or_default();
        let width = widths[index];
        ensure!((0.0..=1000.0).contains(&width), "Invalid ink width");
        if width > 0.0 {
            marks.push((
                index,
                Mark::Ink {
                    native_curve_index: (depth == 0).then_some(index),
                    start: point(0),
                    segments,
                    width,
                    color,
                    dash,
                    highlight: tool == 4,
                    fill: None,
                },
            ));
        }
        offset += 2 * count;
        anchor += (count - 1) / step + 1;
    }
    ensure!(offset == points.len(), "Unmapped handwritten points");
    if let Some(bytes) = a.bytes(spatial, "shapes") {
        let shapes = Keyed::parse(bytes)?;
        marks.extend(shape_marks(&shapes, shapes.root()?)?);
    }
    for group in a.items(spatial, "groupsArrays") {
        let group = Keyed::parse(
            group
                .as_data()
                .context("Unsupported legacy ink group layout")?,
        )?;
        let root = group.root()?;
        let index = group.num(root, "index").unwrap_or_default() as usize;
        let object = group
            .get(root, "inkGroup")
            .context("Missing legacy group object")?;
        for mark in group_marks(&group, object, depth + 1)? {
            marks.push((index, mark));
        }
    }
    marks.sort_by_key(|(index, _)| *index);
    Ok(marks.into_iter().map(|(_, mark)| mark).collect())
}

fn group_marks(a: &Keyed, group: &Value, depth: usize) -> Result<Vec<Mark>> {
    ensure!(depth < 12, "Too many nested ink groups");
    let transform = a
        .scalar_list::<6>(group, "transform")
        .context("Unsupported legacy ink group transform")?;
    let [aa, bb, cc, dd, tx, ty] = transform;
    let apply = |[x, y]: Point| [aa * x + cc * y + tx, bb * x + dd * y + ty];
    let mut marks = Vec::new();
    for item in a.items(group, "inkGroupObjects") {
        let object = a
            .get(item, "object")
            .context("Missing nested group object")?;
        let items = match a.num(item, "type").unwrap_or(-1.0) as i32 {
            0 => group_marks(a, object, depth + 1)?,
            1 => {
                let archive = Keyed::parse(object.as_data().context("Invalid group ink archive")?)?;
                ink(&archive, archive.root()?, depth + 1)?
            }
            2 => shape_marks(a, object)?
                .into_iter()
                .map(|(_, mark)| mark)
                .collect(),
            _ => bail!("Unsupported legacy group item"),
        };
        for mut mark in items {
            match &mut mark {
                Mark::Ink {
                    start,
                    segments,
                    width,
                    ..
                } => {
                    *start = apply(*start);
                    for segment in segments {
                        segment.end = apply(segment.end);
                        segment.controls = segment.controls.map(|points| points.map(apply));
                    }
                    *width *= (aa * dd - bb * cc).abs().sqrt();
                }
                Mark::Outline { commands, .. } => {
                    for point in commands.iter_mut().flat_map(|command| &mut command.points) {
                        *point = apply(*point);
                    }
                }
                _ => bail!("Unsupported visible mark in legacy ink group"),
            }
            marks.push(mark);
        }
    }
    Ok(marks)
}

fn dash_pattern(a: &Keyed, node: &Value) -> Vec<f64> {
    a.items(node, "pattern")
        .into_iter()
        .filter_map(number)
        .filter(|n| *n > 0.0)
        .collect()
}

fn shape_marks(a: &Keyed, root: &Value) -> Result<Vec<(usize, Mark)>> {
    let indices = a.items(root, "indices");
    let kinds = a.items(root, "kinds");
    let shapes = a.items(root, "shapes");
    ensure!(
        indices.len() == shapes.len() && kinds.len() == shapes.len(),
        "Mismatched legacy shape metadata"
    );
    shapes
        .into_iter()
        .zip(kinds)
        .zip(indices)
        .map(|((shape, kind), index)| {
            Ok((
                index
                    .as_unsigned_integer()
                    .context("Invalid legacy shape index")? as usize,
                shape_mark(
                    a,
                    shape,
                    kind.as_string().context("Invalid legacy shape kind")?,
                )?,
            ))
        })
        .collect()
}

fn raw_point(a: &Keyed, value: &Value) -> Option<Point> {
    let items = a.list(value);
    if items.len() != 2 {
        return None;
    }
    Some([number(items[0])?, number(items[1])?])
}

fn path_outline(bytes: &[u8], color: Color) -> Result<Mark> {
    ensure!(
        bytes.len() >= 8 && bytes[..4] == [0x25, 0xb3, 0xe5, 0x48],
        "Unknown legacy erased outline encoding"
    );
    let count = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    ensure!(
        (1..=100_000).contains(&count),
        "Invalid erased outline size"
    );
    let commands = bytes
        .get(8..8 + count)
        .context("Truncated outline commands")?;
    let mut offset = 8 + count;
    let mut result = Vec::with_capacity(count);
    for &kind in commands {
        let length = match kind {
            0 | 1 => 1,
            2 => 2,
            3 => 3,
            4 => 0,
            _ => bail!("Unsupported outline path command"),
        };
        let mut points = Vec::with_capacity(length);
        for _ in 0..length {
            let data = bytes
                .get(offset..offset + 16)
                .context("Truncated erased outline point")?;
            let x = f64::from_le_bytes(data[..8].try_into()?);
            let y = f64::from_le_bytes(data[8..].try_into()?);
            ensure!(x.is_finite() && y.is_finite(), "Invalid outline coordinate");
            points.push([x, y]);
            offset += 16;
        }
        result.push(OutlineCommand { kind, points });
    }
    ensure!(offset == bytes.len(), "Extra data in erased outline");
    Ok(Mark::Outline {
        commands: result,
        color,
    })
}

fn shape_mark(a: &Keyed, shape: &Value, name: &str) -> Result<Mark> {
    let style = a.get(shape, "appearance").unwrap_or(shape);
    let width = a
        .num(style, "strokeWidth")
        .or_else(|| a.num(style, "lineWidth"))
        .unwrap_or(2.0);
    let color = palette(a, style, "strokeColor").unwrap_or(BLACK);
    let fill = palette(a, style, "fillColor");
    let tool = a.num(style, "style").unwrap_or(3.0) as u32;
    let dash = a
        .get(style, "dashStyle")
        .map(|node| dash_pattern(a, node))
        .unwrap_or_default();
    if name == "partialshape" {
        let bytes = a
            .bytes(shape, "strokePath")
            .context("Missing erased shape outline")?;
        return path_outline(bytes, color);
    }
    let (start, segments) = if let (Some(start), Some(end)) = (
        a.scalar_list(shape, "startPt"),
        a.scalar_list(shape, "endPt"),
    ) {
        let controls = a
            .scalar_list(shape, "controlPoint1")
            .zip(a.scalar_list(shape, "controlPoint2"))
            .map(|(a, b)| [a, b]);
        (
            start,
            vec![Segment {
                end,
                controls,
                weight: 1.0,
                opacity: 1.0,
            }],
        )
    } else if matches!(name, "ellipse" | "circle") {
        let corners = a
            .get(shape, "rotatedRect")
            .map(|item| a.items(item, "corners"))
            .unwrap_or_default();
        let corners = corners
            .into_iter()
            .map(|value| raw_point(a, value))
            .collect::<Option<Vec<_>>>()
            .context("Invalid ellipse corners")?;
        ensure!(corners.len() == 4, "Missing rotated ellipse bounds");
        let origin = corners[0];
        let right = [corners[1][0] - origin[0], corners[1][1] - origin[1]];
        let up = [corners[3][0] - origin[0], corners[3][1] - origin[1]];
        let transform = |[x, y]: Point| {
            [
                origin[0] + x * right[0] + y * up[0],
                origin[1] + x * right[1] + y * up[1],
            ]
        };
        let (start, mut segments) = ellipse([0.0, 0.0, 1.0, 1.0]);
        for segment in &mut segments {
            segment.end = transform(segment.end);
            segment.controls = segment.controls.map(|points| points.map(transform));
        }
        (transform(start), segments)
    } else if matches!(name, "rectangle" | "square" | "triangle" | "polygon") {
        let points = a
            .items(shape, "points")
            .into_iter()
            .map(|value| raw_point(a, value))
            .collect::<Option<Vec<_>>>()
            .context("Invalid polygon points")?;
        let start = *points.first().context("Empty polygon")?;
        let closed = a
            .get(shape, "isClosed")
            .and_then(Value::as_boolean)
            .unwrap_or(true);
        let segments = points
            .into_iter()
            .skip(1)
            .chain(closed.then_some(start))
            .map(|end| Segment {
                end,
                controls: None,
                weight: 1.0,
                opacity: 1.0,
            })
            .collect();
        (start, segments)
    } else {
        bail!("Unsupported legacy shape {name}");
    };
    ensure!(
        (0.0..=1000.0).contains(&width),
        "Invalid legacy shape width"
    );
    Ok(Mark::Ink {
        native_curve_index: None,
        start,
        segments,
        width,
        color,
        dash,
        highlight: tool == 4,
        fill,
    })
}

pub(crate) fn ellipse([x, y, w, h]: Rect) -> (Point, Vec<Segment>) {
    let (rx, ry) = (w / 2.0, h / 2.0);
    let (cx, cy) = (x + rx, y + ry);
    let (dx, dy) = (rx * 0.55228475, ry * 0.55228475);
    let points = [
        ([cx + rx, cy + dy], [cx + dx, cy + ry], [cx, cy + ry]),
        ([cx - dx, cy + ry], [cx - rx, cy + dy], [cx - rx, cy]),
        ([cx - rx, cy - dy], [cx - dx, cy - ry], [cx, cy - ry]),
        ([cx + dx, cy - ry], [cx + rx, cy - dy], [cx + rx, cy]),
    ];
    (
        [cx + rx, cy],
        points
            .into_iter()
            .map(|(a, b, end)| Segment {
                end,
                controls: Some([a, b]),
                weight: 1.0,
                opacity: 1.0,
            })
            .collect(),
    )
}

fn note_asset(
    bundle: &mut Bundle,
    base: &str,
    folder: &str,
    name: &str,
) -> Result<std::path::PathBuf> {
    let name = name.strip_prefix('/').unwrap_or(name);
    let name = name
        .strip_prefix(folder)
        .and_then(|rest| rest.strip_prefix('/'))
        .unwrap_or(name);
    bundle.extract(&format!("{base}{folder}/{name}"))
}

fn image_path<'a>(a: &'a Keyed, node: &'a Value, depth: usize) -> Option<&'a str> {
    if depth == 0 {
        return None;
    }
    for key in [
        "contentSnapshot",
        "FigureBackgroundObjectKey",
        "kImageObjectSnapshotKey",
        "figure",
        "background",
        "snapshot",
    ] {
        if let Some(path) = a
            .get(node, key)
            .and_then(|item| image_path(a, item, depth - 1))
        {
            return Some(path);
        }
    }
    a.string(node, "relativePath")
}

fn attributed(
    a: &Keyed,
    node: &Value,
    rect: Rect,
    rotation: f64,
    fill: Option<Color>,
) -> Result<Mark> {
    let text = node
        .as_string()
        .or_else(|| a.string(node, "stringKey"))
        .or_else(|| a.string(node, "string"))
        .or_else(|| a.string(node, "NS.string"))
        .context("Unsupported legacy attributed text storage")?;
    let mut runs = Vec::new();
    for run in a.items(node, "subRangesKey") {
        let attrs = a.get(run, "subRangeOtherAttributesKey").unwrap_or(run);
        let font = a.get(run, "subRangeFontKey").unwrap_or(attrs);
        let range = a
            .scalar_list::<2>(run, "subRangeRangeKey")
            .or_else(|| a.scalar_list(run, "range"))
            .or_else(|| {
                let start = a.num(run, "subRangeStartKey")?;
                let length = a.num(run, "subRangeLengthKey")?;
                Some([start, length])
            });
        let Some([loc, len]) = range else { continue };
        if loc < 0.0 || len <= 0.0 {
            continue;
        }
        runs.push(TextRun {
            range: [loc as usize, len as usize],
            font: a.string(font, "NSFontNameAttribute").map(str::to_owned),
            size: a.num(font, "NSFontSizeAttribute"),
            color: palette(a, run, "subRangeColorCrossPlatformKey")
                .or_else(|| palette(a, run, "subRangeColorKey")),
            underline: a.num(attrs, "NSUnderline").is_some_and(|n| n != 0.0),
            strike: a.num(attrs, "NSStrikethrough").is_some_and(|n| n != 0.0),
            baseline: a.num(attrs, "NSBaselineOffset"),
        });
    }
    Ok(Mark::Text {
        rect,
        text: text.to_owned(),
        font: "Helvetica".into(),
        size: 14.0,
        rotation,
        color: BLACK,
        runs,
        fill,
        start: 0,
    })
}

fn asset_marks(bundle: &mut Bundle, a: &Keyed, rich: &Value, base: &str) -> Result<Vec<Mark>> {
    let mut marks = Vec::new();
    for media in a.items(rich, "mediaObjects") {
        let class = a.class(media).unwrap_or("");
        let bounds = a.scalar_list::<4>(media, "bounds");
        let origin = a
            .scalar_list::<2>(media, "documentOrigin")
            .or_else(|| a.scalar_list(media, "documentContentOrigin"))
            .or_else(|| bounds.map(|b| [b[0], b[1]]));
        let size = a
            .scalar_list::<2>(media, "unscaledContentSize")
            .or_else(|| bounds.map(|b| [b[2], b[3]]));
        let (origin, size) = origin
            .zip(size)
            .with_context(|| format!("Missing legacy media placement for {class}"))?;
        ensure!(size[0] > 0.0 && size[1] > 0.0, "Invalid media dimensions");
        let rect = [origin[0], origin[1], size[0], size[1]];
        let rotation = a.num(media, "rotationDegrees").unwrap_or(0.0);
        let rotation = if rotation.abs() > std::f64::consts::TAU {
            rotation.to_radians()
        } else {
            rotation
        };
        let mark = if class.contains("Image") || image_path(a, media, 6).is_some() {
            let name = image_path(a, media, 6).context("Missing image snapshot")?;
            let path = note_asset(bundle, base, "Images", name)?;
            let figure = a.get(media, "figure").unwrap_or(media);
            let crop = a
                .scalar_list::<4>(figure, "FigureCropRectKey")
                .or_else(|| a.scalar_list::<4>(media, "FigureCropRectKey"))
                .filter(|r| r[2] > 0.0 && r[3] > 0.0);
            ensure!(
                a.string(media, "captionFieldText")
                    .is_none_or(str::is_empty),
                "Unsupported legacy image caption"
            );
            Mark::Image {
                path,
                rect,
                crop,
                rotation,
                normalized_crop: false,
            }
        } else if class.contains("Text") {
            let store = a.get(media, "textStore").unwrap_or(media);
            let text = a
                .get(store, "attributedString")
                .or_else(|| a.get(store, "NBAttributedBackingString"))
                .or_else(|| a.get(store, "text"))
                .context("Missing positioned text")?;
            let paper = a
                .get(media, "kCanvasMediaObjectPaperAttributes")
                .unwrap_or(media);
            let fill =
                palette(a, paper, "paperColor").or_else(|| palette(a, media, "backgroundColor"));
            attributed(a, text, rect, rotation, fill)?
        } else if class == "CanvasMediaObject" {
            let style = a
                .get(media, "paperStyleObject")
                .context("Missing legacy card style")?;
            ensure!(
                a.num(style, "paperImageIndex").unwrap_or(-1.0) < 0.0,
                "Unsupported custom legacy card paper"
            );
            let paper = palette(a, style, "paperColor").unwrap_or(WHITE);
            let settings = a
                .get(media, "kCanvasMediaObjectPaperAttributes")
                .unwrap_or(media);
            Mark::Card {
                rect,
                rotation,
                paper,
                rule: paper_rule(a, settings),
            }
        } else if class.contains("Math") {
            let latex = a
                .string(media, "latex")
                .context("Missing equation markup")?;
            let path = crate::math::render(latex, palette(a, media, "color"), bundle.scratch())?;
            Mark::Equation {
                path,
                rect,
                rotation,
            }
        } else {
            bail!("Unsupported visible legacy media object {class}");
        };
        marks.push((a.num(media, "zIndex").unwrap_or(0.0), mark));
    }
    marks.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(marks.into_iter().map(|(_, mark)| mark).collect())
}

fn paper_rule(a: &Keyed, settings: &Value) -> &'static str {
    let rule_code = a
        .string(settings, "lineStyle2")
        .or_else(|| a.string(settings, "lineStyle"))
        .unwrap_or("")
        .to_ascii_lowercase();
    match rule_code.split(':').next().unwrap_or("") {
        "grid" | "graph" => "grid",
        "dot" | "dots" | "dotted" => "dots",
        "lined" | "ruled" | "lines" => "ruled",
        _ => "plain",
    }
}

pub(crate) fn decode(bundle: &mut Bundle, session: &str) -> Result<Scene> {
    let base = session
        .strip_suffix("Session.plist")
        .context("Invalid note bundle name")?;
    let a = Keyed::parse(&bundle.read(session)?)?;
    let root = a.root()?;
    let version = a.num(root, "sessionFormatVersion").unwrap_or_default() as u64;
    ensure!(
        matches!(version, 4..=9),
        "Unsupported legacy session format {version}"
    );
    let rich = a
        .get(root, "richText")
        .context("Missing legacy document state")?;
    let model = a
        .get(root, "NBNoteTakingSessionDocumentPaperLayoutModelKey")
        .unwrap_or(rich);
    let settings = a
        .get(model, "documentPaperAttributes")
        .or_else(|| a.get(model, "paperAttributes"))
        .or_else(|| a.get(rich, "paperAttributes"))
        .unwrap_or(model);
    let mut paper_size = a
        .scalar_list::<2>(settings, "paperSize")
        .or_else(|| a.scalar_list(settings, "pageSize"))
        .unwrap_or_else(|| match a.string(settings, "paperSize") {
            Some("a4") => [595.28, 841.89],
            Some("legal") => [612.0, 1008.0],
            _ => [612.0, 792.0],
        });
    if a.string(settings, "paperOrientation") == Some("landscape") {
        paper_size.swap(0, 1);
    }
    let width = a
        .get(rich, "reflowState")
        .and_then(|node| a.num(node, "pageWidthInDocumentCoordsKey"))
        .filter(|w| *w > 0.0)
        .or_else(|| {
            let locked = a
                .string(settings, "paperSizingBehavior")?
                .strip_prefix("lockedWidth:")?;
            locked.split(':').next()?.parse().ok()
        })
        .unwrap_or(paper_size[0]);
    let height = width * paper_size[1] / paper_size[0];
    let mut mappings = BTreeMap::new();
    let mut minimum = 1;
    let layouts = a
        .get(model, "pageLayoutArray")
        .or_else(|| a.get(rich, "pageLayoutArray"));
    for (index, item) in layouts
        .map(|items| a.list(items))
        .unwrap_or_default()
        .into_iter()
        .enumerate()
    {
        let page = a
            .num(item, "kPageLayoutDocumentPageNumberKey")
            .unwrap_or((index + 1) as f64) as usize;
        ensure!((1..=1000).contains(&page), "Invalid legacy page index");
        minimum = minimum.max(page);
        let source_page = a
            .num(item, "kPageLayoutPDFPageNumberKey")
            .unwrap_or_default() as usize;
        let source_name = a
            .string(item, "kPageLayoutPDFFileNameKey")
            .or_else(|| a.string(a.get(item, "kPageLayoutPDFFileKey")?, "pdfFileName"));
        match (source_name, source_page) {
            (Some(name), 1..) => {
                let path = note_asset(bundle, base, "PDFs", name)?;
                ensure!(
                    mappings
                        .insert(
                            page,
                            Background {
                                path,
                                page: source_page
                            }
                        )
                        .is_none(),
                    "Duplicate PDF mapping for note page {page}"
                );
            }
            (None, _) => {}
            _ => bail!("Incomplete imported PDF mapping"),
        }
    }
    if mappings.is_empty() {
        let pdf_prefix = format!("{base}PDFs/");
        ensure!(
            !bundle
                .names()
                .any(|name| name.starts_with(&pdf_prefix)
                    && name.to_ascii_lowercase().ends_with(".pdf")),
            "Imported PDF is present, but its page mapping is unavailable"
        );
    }
    let mut marks = asset_marks(bundle, &a, rich, base)?;
    let writing = a
        .get(rich, "Handwriting Overlay")
        .and_then(|node| a.get(node, "SpatialHash"));
    if let Some(spatial) = writing {
        marks.extend(ink(&a, spatial, 0)?);
    }
    let declared = a
        .num(model, "pageCount")
        .or_else(|| a.num(rich, "pageCount"))
        .unwrap_or_default() as usize;
    minimum = minimum.max(declared);
    let furthest = marks
        .iter()
        .map(|item| item.y_bounds().1)
        .fold(0.0, f64::max);
    let mut pages = Vec::new();
    let mut y = 0.0;
    let paper = palette(&a, settings, "paperColor").unwrap_or(WHITE);
    let rule = paper_rule(&a, settings);
    let main_text = a
        .get(rich, "attributedString")
        .or_else(|| a.get(rich, "NBAttributedBackingString"))
        .map(|node| {
            attributed(
                &a,
                node,
                [36.0, 36.0, width - 72.0, height - 72.0],
                0.0,
                None,
            )
        })
        .transpose()?;
    let mut text_start = 0;
    let text_length = main_text.as_ref().map(text_length).unwrap_or_default();
    while pages.len() < minimum || y + 0.05 < furthest || text_start < text_length {
        ensure!(pages.len() < 1000, "Legacy note exceeds 1,000 pages");
        let bg = mappings.remove(&(pages.len() + 1));
        let h = match &bg {
            Some(source) => {
                let [w, h] = pdf_size(&source.path, source.page)?;
                width * h / w
            }
            None => height,
        };
        let mut page = Page::new([width, h])?;
        page.background = bg;
        page.paper = paper;
        page.rule = rule;
        if text_start < text_length
            && let Some(mut text) = main_text.clone()
        {
            if let Mark::Text { rect, start, .. } = &mut text {
                rect[3] = (h - 72.0).max(1.0);
                *start = text_start;
            }
            text_start += text_visible(&text)?;
            page.marks.push(text);
        }
        for mark in &marks {
            let (first, last) = mark.y_bounds();
            if first < y + h && last >= y {
                let mut mark = mark.clone();
                mark.translate_y(-y);
                page.marks.push(mark);
            }
        }
        pages.push(page);
        y += h;
    }
    Ok(Scene { pages })
}

pub(crate) fn ordered_recording_names(bytes: &[u8]) -> Result<Vec<String>> {
    fn collect(value: &Value, out: &mut Vec<String>, depth: usize) {
        if depth > 32 {
            return;
        }
        match value {
            Value::Array(items) => items.iter().for_each(|item| collect(item, out, depth + 1)),
            Value::Dictionary(items) => items
                .values()
                .for_each(|item| collect(item, out, depth + 1)),
            Value::String(text) => out.push(text.clone()),
            _ => {}
        }
    }
    let archive = Keyed::parse(bytes)?;
    let mut names = Vec::new();
    // Keyed archivers store the objects in encounter order.
    collect(&archive.archive, &mut names, 0);
    Ok(names)
}
