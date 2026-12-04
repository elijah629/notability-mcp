use std::{
    collections::HashSet,
    fs::File,
    io::{Cursor, Read, Seek, Write, copy},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use plist::{Dictionary, Uid, Value};
use serde::Deserialize;
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

use crate::writer::{Ink, check_points, pen, polyline};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stroke {
    points: Vec<[f32; 2]>,
    #[serde(default = "pen")]
    width: f32,
    #[serde(default)]
    color: Option<[u8; 4]>,
    #[serde(default)]
    highlighter: bool,
    #[serde(default)]
    cubic: bool,
}

impl Stroke {
    pub fn new(
        points: Vec<[f32; 2]>,
        width: f32,
        color: Option<[u8; 4]>,
        highlighter: bool,
        cubic: bool,
    ) -> Self {
        Self {
            points,
            width,
            color,
            highlighter,
            cubic,
        }
    }
}

fn dictionary(value: &Value) -> Result<&Dictionary> {
    value
        .as_dictionary()
        .context("Unsupported session dictionary")
}

fn uid(value: Option<&Value>) -> Result<usize> {
    Ok(value
        .and_then(Value::as_uid)
        .context("Unsupported session reference")?
        .get()
        .try_into()?)
}

fn object(objects: &[Value], key: Option<&Value>) -> Result<usize> {
    let index = uid(key)?;
    ensure!(
        index > 0 && index < objects.len(),
        "Invalid session reference"
    );
    Ok(index)
}

fn count(objects: &[Value], spatial: &Dictionary, key: &str) -> Result<usize> {
    let value = spatial.get(key).context("Missing curve count")?;
    let value = if value.as_uid().is_some() {
        &objects[object(objects, Some(value))?]
    } else {
        value
    };
    Ok(value
        .as_unsigned_integer()
        .context("Invalid curve count")?
        .try_into()?)
}

enum InkChange<'a> {
    Append(&'a Ink),
    Move(&'a [(usize, f32, f32)]),
}

fn edit_session(
    bytes: &[u8],
    change: InkChange<'_>,
    title: Option<&str>,
) -> Result<(Vec<u8>, usize)> {
    let mut archive = Value::from_reader(Cursor::new(bytes))?;
    let root = archive
        .as_dictionary_mut()
        .context("Invalid session archive")?;
    ensure!(
        root.get("$archiver").and_then(Value::as_string) == Some("GLKeyedArchiver"),
        "Imported ink editing requires a GLKeyedArchiver session"
    );
    let top = dictionary(root.get("$top").context("Missing session root")?)?;
    let session_id = uid(top.get("$0").or_else(|| top.get("root")))?;
    let objects = root
        .get_mut("$objects")
        .and_then(Value::as_array_mut)
        .context("Missing session objects")?;
    let session = dictionary(objects.get(session_id).context("Missing session")?)?;
    let rich = dictionary(&objects[object(objects, session.get("richText"))?])?;
    let overlay = dictionary(&objects[object(objects, rich.get("Handwriting Overlay"))?])?;
    let spatial_id = object(objects, overlay.get("SpatialHash"))?;
    let mut spatial = dictionary(&objects[spatial_id])?.clone();
    let curves = count(objects, &spatial, "numcurves")?;
    let points = count(objects, &spatial, "numpoints")?;
    match change {
        InkChange::Move(moves) => {
            let counts = curve_bytes(objects, &spatial, "curvesnumpoints")?.0;
            ensure!(
                curves.checked_mul(4) == Some(counts.len()),
                "Incompatible curve length column"
            );
            let (data, indirect) = curve_bytes(objects, &spatial, "curvespoints")?;
            ensure!(
                points.checked_mul(8) == Some(data.len()),
                "Incompatible curve point column"
            );
            let mut moved = data.to_vec();
            relocate_points(counts, &mut moved, moves)?;
            replace(
                objects,
                &mut spatial,
                "curvespoints",
                Value::Data(moved),
                indirect,
            );
        }
        InkChange::Append(addition) => {
            let anchors = count(objects, &spatial, "numfractionalwidths")?;
            let options = vec![0; addition.styles.len() * 8];
            for (key, append, count, stride) in [
                ("curvesnumpoints", &addition.lengths, curves, 4),
                ("curvespoints", &addition.points, points, 8),
                ("curveswidth", &addition.widths, curves, 4),
                ("curvescolors", &addition.colors, curves, 4),
                ("curvesstyles", &addition.styles, curves, 1),
                ("curveUUIDs", &addition.uuids, curves, 16),
                ("options", &options, curves, 8),
                (
                    "curvesfractionalwidths",
                    &addition.widths_by_anchor,
                    anchors,
                    4,
                ),
                ("curvesforces", &addition.widths_by_anchor, anchors, 4),
                ("curvesazimuthunitvector", &addition.azimuths, anchors, 8),
                ("curvesaltitudeangles", &addition.altitude, anchors, 4),
            ] {
                let value = spatial.get(key).context("Missing curve data")?;
                let indirect = value.as_uid().is_some();
                let value = if indirect {
                    &objects[object(objects, Some(value))?]
                } else {
                    value
                };
                let mut data = value.as_data().context("Unsupported curve data")?.to_vec();
                ensure!(
                    count.checked_mul(stride) == Some(data.len()),
                    "Incompatible curve layout for {key}"
                );
                data.extend_from_slice(append);
                let value = Value::Data(data);
                replace(objects, &mut spatial, key, value, indirect);
            }
            for (key, updated) in [
                ("numcurves", curves + addition.styles.len()),
                ("numpoints", points + addition.points.len() / 8),
                (
                    "numfractionalwidths",
                    anchors + addition.widths_by_anchor.len() / 4,
                ),
            ] {
                let indirect = spatial.get(key).and_then(Value::as_uid).is_some();
                replace(
                    objects,
                    &mut spatial,
                    key,
                    Value::Integer((updated as u64).into()),
                    indirect,
                );
            }
        }
    }
    objects[spatial_id] = Value::Dictionary(spatial);
    if let Some(title) = title {
        validate_session_class(objects, session_id)?;
        rename(objects, session_id, "name", title)?;
    }
    let mut encoded = Vec::new();
    archive.to_writer_binary(&mut encoded)?;
    Ok((encoded, curves))
}

fn curve_bytes<'a>(
    objects: &'a [Value],
    spatial: &'a Dictionary,
    key: &str,
) -> Result<(&'a [u8], bool)> {
    let value = spatial.get(key).context("Missing curve data")?;
    let indirect = value.as_uid().is_some();
    let value = if indirect {
        &objects[object(objects, Some(value))?]
    } else {
        value
    };
    Ok((value.as_data().context("Unsupported curve data")?, indirect))
}

fn relocate_points(counts: &[u8], points: &mut [u8], moves: &[(usize, f32, f32)]) -> Result<()> {
    use std::collections::BTreeMap;

    ensure!(
        counts.len().is_multiple_of(4) && points.len().is_multiple_of(8),
        "Invalid raw curve columns"
    );
    ensure!(
        (1..=4096).contains(&moves.len()),
        "Provide 1 to 4096 stroke moves"
    );
    let mut by_index = BTreeMap::new();
    for &(index, dx, dy) in moves {
        ensure!(
            index < counts.len() / 4,
            "Raw stroke index {index} is out of range"
        );
        check_points(&[[dx, dy]])?;
        ensure!(
            by_index.insert(index, (dx, dy)).is_none(),
            "Duplicate raw stroke index {index}"
        );
    }

    let mut offset = 0usize;
    for (index, length) in counts.chunks_exact(4).enumerate() {
        let len = usize::try_from(u32::from_le_bytes(length.try_into()?))?;
        let end = len
            .checked_mul(8)
            .and_then(|bytes| offset.checked_add(bytes))
            .context("Raw point column is too large")?;
        ensure!(end <= points.len(), "Raw curve lengths exceed point column");
        if let Some(&(dx, dy)) = by_index.get(&index) {
            ensure!(
                len > 0 && (len - 1).is_multiple_of(3),
                "Unsupported raw curve {index}"
            );
            for point in points[offset..end].chunks_exact_mut(8) {
                let x = f32::from_le_bytes(point[..4].try_into()?) + dx;
                let y = f32::from_le_bytes(point[4..].try_into()?) + dy;
                check_points(&[[x, y]])?;
                point[..4].copy_from_slice(&x.to_le_bytes());
                point[4..].copy_from_slice(&y.to_le_bytes());
            }
        }
        offset = end;
    }
    ensure!(
        offset == points.len(),
        "Raw curve lengths do not match point column"
    );
    Ok(())
}

fn replace(
    objects: &mut Vec<Value>,
    dictionary: &mut Dictionary,
    key: &str,
    value: Value,
    indirect: bool,
) {
    let value = if indirect {
        let index = objects.len();
        objects.push(value);
        Value::Uid(Uid::new(index as u64))
    } else {
        value
    };
    dictionary.insert(key.into(), value);
}

fn rename(objects: &mut Vec<Value>, id: usize, field: &str, value: &str) -> Result<()> {
    let mut entry = dictionary(objects.get(id).context("Missing identity object")?)?.clone();
    let previous = entry.get(field).context("Missing identity field")?;
    let indirect = previous.as_uid().is_some();
    let previous = if indirect {
        &objects[object(objects, Some(previous))?]
    } else {
        previous
    };
    ensure!(previous.as_string().is_some(), "Unsupported identity field");
    // Add a new string/UID; another entry may share the old string, especially
    // the package path, which must not be renamed without updating asset paths.
    replace(
        objects,
        &mut entry,
        field,
        Value::String(value.to_owned()),
        indirect,
    );
    objects[id] = Value::Dictionary(entry);
    Ok(())
}

fn uuid_string(raw: [u8; 16]) -> String {
    raw.iter()
        .enumerate()
        .map(|(i, byte)| {
            if [4, 6, 8, 10].contains(&i) {
                format!("-{byte:02X}")
            } else {
                format!("{byte:02X}")
            }
        })
        .collect()
}

fn reidentify_metadata(bytes: &[u8], title: &str) -> Result<Vec<u8>> {
    let mut archive = Value::from_reader(Cursor::new(bytes))?;
    let root = archive
        .as_dictionary_mut()
        .context("Invalid note metadata archive")?;
    ensure!(
        root.get("$archiver").and_then(Value::as_string) == Some("NSKeyedArchiver"),
        "Unknown native note identity format"
    );
    let top = dictionary(root.get("$top").context("Missing metadata root")?)?;
    let info_id = uid(top.get("root"))?;
    let objects = root
        .get_mut("$objects")
        .and_then(Value::as_array_mut)
        .context("Missing metadata objects")?;
    let info = dictionary(
        objects
            .get(info_id)
            .context("Missing metadata identity object")?,
    )?;
    let class = dictionary(&objects[object(objects, info.get("$class"))?])?;
    ensure!(
        class.get("$classname").and_then(Value::as_string) == Some("SessionInfo"),
        "Unknown native note identity object"
    );
    let old = info.get("uuidKey").context("Missing note UUID")?;
    let old = if old.as_uid().is_some() {
        &objects[object(objects, Some(old))?]
    } else {
        old
    };
    let old = old.as_string().context("Unsupported note UUID")?;
    ensure!(
        old.len() == 36
            && old.bytes().enumerate().all(|(i, byte)| {
                if [8, 13, 18, 23].contains(&i) {
                    byte == b'-'
                } else {
                    byte.is_ascii_hexdigit()
                }
            }),
        "Invalid note UUID"
    );
    rename(objects, info_id, "uuidKey", &uuid_string(stroke_uuid()?))?;
    rename(objects, info_id, "noteName", title)?;
    let mut encoded = Vec::new();
    archive.to_writer_binary(&mut encoded)?;
    Ok(encoded)
}

fn validate_session_class(objects: &[Value], session_id: usize) -> Result<()> {
    let session = dictionary(objects.get(session_id).context("Missing session")?)?;
    let class = dictionary(&objects[object(objects, session.get("$class"))?])?;
    ensure!(
        class.get("$classname").and_then(Value::as_string) == Some("NoteTakingSession"),
        "Unknown native session object"
    );
    Ok(())
}

fn rename_session(bytes: &[u8], title: &str) -> Result<Vec<u8>> {
    let mut archive = Value::from_reader(Cursor::new(bytes))?;
    let root = archive
        .as_dictionary_mut()
        .context("Invalid session archive")?;
    ensure!(
        root.get("$archiver").and_then(Value::as_string) == Some("GLKeyedArchiver"),
        "Unknown native session format"
    );
    let top = dictionary(root.get("$top").context("Missing session root")?)?;
    let session_id = uid(top.get("$0").or_else(|| top.get("root")))?;
    let objects = root
        .get_mut("$objects")
        .and_then(Value::as_array_mut)
        .context("Missing session objects")?;
    validate_session_class(objects, session_id)?;
    rename(objects, session_id, "name", title)?;
    let mut encoded = Vec::new();
    archive.to_writer_binary(&mut encoded)?;
    Ok(encoded)
}

fn make_ink(strokes: &[Stroke], max_strokes: usize, max_points: usize) -> Result<Ink> {
    ensure!(
        (1..=max_strokes).contains(&strokes.len()),
        "Provide 1 to {max_strokes} strokes"
    );
    let mut points = 0usize;
    let mut ink = Ink::default();
    for stroke in strokes {
        check_points(&stroke.points)?;
        points = points
            .checked_add(stroke.points.len())
            .context("Point count overflow")?;
        ensure!(points <= max_points, "Append at most {max_points} points");
        let (style, color) = if stroke.highlighter {
            (4, [255, 255, 0, 107])
        } else {
            (3, [0, 0, 0, 255])
        };
        let linear;
        let curve = if stroke.cubic {
            stroke.points.as_slice()
        } else {
            linear = polyline(&stroke.points);
            linear.as_slice()
        };
        ink.stroke(
            curve,
            stroke.width,
            stroke.color.unwrap_or(color),
            style,
            stroke_uuid()?,
        )?;
    }
    Ok(ink)
}

/// Append editable strokes in document coordinates, keeping note identity unchanged.
pub fn append_ink(input: &Path, output: &Path, strokes: &[Stroke]) -> Result<()> {
    let ink = make_ink(strokes, 256, 20_000)?;
    repack(input, output, None, Some(InkChange::Append(&ink)))
}

/// Make a separate legacy copy with fresh identity; supported modern bundles are
/// copied byte-for-byte because their native identity format isn't editable here.
pub fn copy_native(input: &Path, output: &Path, title: &str) -> Result<()> {
    repack(input, output, Some(title), None)
}

/// Append editable strokes to a separately identified legacy copy.
pub fn append_ink_copy(input: &Path, output: &Path, strokes: &[Stroke], title: &str) -> Result<()> {
    let ink = make_ink(strokes, 4096, 150_000)?;
    repack(input, output, Some(title), Some(InkChange::Append(&ink)))
}

/// Move selected zero-based archive curve indices by native document-coordinate
/// deltas on a new legacy note. Unlike a render/rewrite, this preserves the
/// selected curves’ IDs, pressure, style, and all untouched point columns.
pub fn move_ink_copy(
    input: &Path,
    output: &Path,
    moves: &[(usize, f32, f32)],
    title: &str,
) -> Result<()> {
    repack(input, output, Some(title), Some(InkChange::Move(moves)))
}

fn read_metadata(archive: &mut ZipArchive<File>, index: usize) -> Result<Vec<u8>> {
    const MAX: u64 = 64 * 1024 * 1024;
    let mut item = archive.by_index(index)?;
    let size = item.size();
    ensure!(size <= MAX, "Note metadata exceeds 64 MiB");
    let mut bytes = Vec::new();
    (&mut item).take(size + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == size, "Unexpected note metadata size");
    Ok(bytes)
}

struct Inventory {
    session: Option<usize>,
    metadata: Option<usize>,
    modern: Option<usize>,
    version: Option<usize>,
}

fn open_native(input: &Path, separate: bool) -> Result<(ZipArchive<File>, Inventory)> {
    let source = File::open(input)?;
    if separate {
        ensure!(
            source.metadata()?.len() <= 256 * 1024 * 1024,
            "Native copy exceeds 256 MiB"
        );
    }
    let mut original = ZipArchive::new(source)?;
    ensure!(original.len() <= 20_000, "Too many note entries");
    let mut entries = HashSet::new();
    let mut session = None;
    let mut metadata = None;
    let mut modern = None;
    let mut version = None;
    for index in 0..original.len() {
        let file = original.by_index(index)?;
        let name = file.name()?;
        ensure!(
            !file.is_symlink()
                && file.enclosed_name().is_some()
                && !name.contains(['\\', '\0'])
                && entries.insert(name.to_string()),
            "Invalid or duplicate note entry"
        );
        match name.as_ref() {
            "noteBundle" => modern = Some(index),
            "version" => version = Some(index),
            _ => {}
        }
        match name.rsplit('/').next() {
            Some("Session.plist") => ensure!(
                session.replace(index).is_none(),
                "Multiple sessions in the same archive"
            ),
            Some("metadata.plist") if separate => {
                ensure!(
                    metadata.replace(index).is_none(),
                    "Multiple identity records in the same archive"
                );
            }
            _ => {}
        }
    }
    Ok((
        original,
        Inventory {
            session,
            metadata,
            modern,
            version,
        },
    ))
}

/// Reject unsupported native layouts before doing expensive handwriting work.
pub fn validate_native_ink(input: &Path) -> Result<usize> {
    let (mut original, found) = open_native(input, true)?;
    ensure!(
        found.modern.is_none(),
        "Native writing is currently limited to compatible legacy .note files; modern NoteBundle files can be copied but not edited"
    );
    let session = found
        .session
        .context("No compatible legacy session in this note")?;
    let metadata = found
        .metadata
        .context("No supported note identity record; cannot safely duplicate this note")?;
    let (_, curves) = edit_session(
        &read_metadata(&mut original, session)?,
        InkChange::Append(&Ink::default()),
        Some("Validation"),
    )?;
    reidentify_metadata(&read_metadata(&mut original, metadata)?, "Validation")?;
    Ok(curves)
}

fn repack(
    input: &Path,
    output: &Path,
    title: Option<&str>,
    ink: Option<InkChange<'_>>,
) -> Result<()> {
    if let Some(title) = title {
        ensure!(
            !title.trim().is_empty() && title.chars().count() <= 160 && !title.contains('\0'),
            "Provide a note title of 1 to 160 characters"
        );
    }
    let (
        mut original,
        Inventory {
            session,
            metadata,
            modern,
            version,
        },
    ) = open_native(input, title.is_some())?;
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if let Some(bundle) = modern {
        ensure!(
            ink.is_none(),
            "Native writing is currently limited to compatible legacy .note files; modern NoteBundle files can be copied but not edited"
        );
        ensure!(session.is_none(), "Ambiguous native note format");
        let version = version.context("Missing modern note version")?;
        let mut version_file = original.by_index(version)?;
        ensure!(version_file.size() == 1, "Unsupported modern note version");
        let mut marker = [0];
        version_file.read_exact(&mut marker)?;
        ensure!(
            matches!(marker, [1] | [b'1']),
            "Unsupported modern note version"
        );
        drop(version_file);
        ensure!(
            original.by_index(bundle)?.size() >= 8,
            "Empty modern note bundle"
        );
        let mut staging = tempfile::NamedTempFile::new_in(parent)?;
        let mut source = original.into_inner();
        source.rewind()?;
        copy(&mut source, staging.as_file_mut())?;
        staging.as_file().sync_all()?;
        staging.persist_noclobber(output)?;
        return Ok(());
    }
    let session = session.context("No compatible legacy session in this note")?;
    let session_bytes = read_metadata(&mut original, session)?;
    let session_bytes = match (ink, title) {
        (Some(ink), title) => edit_session(&session_bytes, ink, title)?.0,
        (None, Some(title)) => rename_session(&session_bytes, title)?,
        (None, None) => bail!("No native copy changes requested"),
    };
    let metadata = if let Some(title) = title {
        let index = metadata
            .context("No supported note identity record; cannot safely duplicate this note")?;
        Some((
            index,
            reidentify_metadata(&read_metadata(&mut original, index)?, title)?,
        ))
    } else {
        None
    };
    let mut staging = tempfile::NamedTempFile::new_in(parent)?;
    let mut writer = ZipWriter::new(staging.as_file_mut());
    for index in 0..original.len() {
        let file = original.by_index(index)?;
        let changed = if index == session {
            Some(session_bytes.as_slice())
        } else {
            metadata
                .as_ref()
                .filter(|(at, _)| *at == index)
                .map(|(_, bytes)| bytes.as_slice())
        };
        if let Some(bytes) = changed {
            writer.start_file(file.name()?.into_owned(), SimpleFileOptions::default())?;
            writer.write_all(bytes)?;
        } else {
            writer.raw_copy_file(file)?;
        }
    }
    writer.finish()?.sync_all()?;
    staging.persist_noclobber(output)?;
    Ok(())
}

fn stroke_uuid() -> Result<[u8; 16]> {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes)
        .map_err(|error| anyhow::anyhow!("Generate stroke identifier: {error}"))?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::relocate_points;

    #[test]
    fn relocate_only_selected_curve_controls_and_endpoints() {
        let counts: Vec<_> = [1u32, 4, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let points: Vec<_> = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut moved = points.clone();
        relocate_points(&counts, &mut moved, &[(1, 10., -1.)]).unwrap();
        assert_eq!(&moved[..8], &points[..8]);
        assert_eq!(&moved[40..], &points[40..]);
        let selected: Vec<_> = moved[8..40]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(selected, [12., 2., 14., 4., 16., 6., 18., 8.]);
    }

    #[test]
    fn invalid_relocation_is_rejected() {
        let lengths = 1u32.to_le_bytes();
        let mut points = [0; 8];
        for moves in [
            vec![(0, 1., 0.), (0, 1., 0.)],
            vec![(1, 1., 0.)],
            vec![(0, f32::INFINITY, 0.)],
        ] {
            assert!(relocate_points(&lengths, &mut points, &moves).is_err());
        }
        assert!(relocate_points(&2u32.to_le_bytes(), &mut points, &[(0, 1., 0.)]).is_err());
    }
}
