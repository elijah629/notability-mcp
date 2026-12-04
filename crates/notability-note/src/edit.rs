use std::{collections::HashSet, fs::File, io::{Cursor, Read, Write}, path::Path};

use anyhow::{Context, Result, ensure};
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
}

fn dictionary(value: &Value) -> Result<&Dictionary> {
    value.as_dictionary().context("Unsupported session dictionary")
}

fn uid(value: Option<&Value>) -> Result<usize> {
    Ok(value.and_then(Value::as_uid).context("Unsupported session reference")?.get().try_into()?)
}

fn object(objects: &[Value], key: Option<&Value>) -> Result<usize> {
    let index = uid(key)?;
    ensure!(index > 0 && index < objects.len(), "Invalid session reference");
    Ok(index)
}

fn count(objects: &[Value], spatial: &Dictionary, key: &str) -> Result<usize> {
    let value = spatial.get(key).context("Missing curve count")?;
    let value = if value.as_uid().is_some() { &objects[object(objects, Some(value))?] } else { value };
    Ok(value.as_unsigned_integer().context("Invalid curve count")?.try_into()?)
}

fn edit_session(bytes: &[u8], addition: &Ink) -> Result<Vec<u8>> {
    let mut archive = Value::from_reader(Cursor::new(bytes))?;
    let root = archive.as_dictionary_mut().context("Invalid session archive")?;
    ensure!(root.get("$archiver").and_then(Value::as_string) == Some("GLKeyedArchiver"),
        "Imported ink editing requires a GLKeyedArchiver session");
    let top = dictionary(root.get("$top").context("Missing session root")?)?;
    let session_id = uid(top.get("$0").or_else(|| top.get("root")))?;
    let objects = root.get_mut("$objects").and_then(Value::as_array_mut).context("Missing session objects")?;
    let session = dictionary(objects.get(session_id).context("Missing session")?)?;
    let rich = dictionary(&objects[object(objects, session.get("richText"))?])?;
    let overlay = dictionary(&objects[object(objects, rich.get("Handwriting Overlay"))?])?;
    let spatial_id = object(objects, overlay.get("SpatialHash"))?;
    let mut spatial = dictionary(&objects[spatial_id])?.clone();
    let curves = count(objects, &spatial, "numcurves")?;
    let points = count(objects, &spatial, "numpoints")?;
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
        ("curvesfractionalwidths", &addition.widths_by_anchor, anchors, 4),
        ("curvesforces", &addition.widths_by_anchor, anchors, 4),
        ("curvesazimuthunitvector", &addition.azimuths, anchors, 8),
        ("curvesaltitudeangles", &addition.altitude, anchors, 4),
    ] {
        let value = spatial.get(key).context("Missing curve data")?;
        let indirect = value.as_uid().is_some();
        let value = if indirect { &objects[object(objects, Some(value))?] } else { value };
        let mut data = value.as_data().context("Unsupported curve data")?.to_vec();
        ensure!(count.checked_mul(stride) == Some(data.len()), "Incompatible curve layout for {key}");
        data.extend_from_slice(append);
        let value = Value::Data(data);
        replace(objects, &mut spatial, key, value, indirect);
    }
    for (key, updated) in [
        ("numcurves", curves + addition.styles.len()),
        ("numpoints", points + addition.points.len() / 8),
        ("numfractionalwidths", anchors + addition.widths_by_anchor.len() / 4),
    ] {
        let indirect = spatial.get(key).and_then(Value::as_uid).is_some();
        replace(objects, &mut spatial, key, Value::Integer((updated as u64).into()), indirect);
    }
    objects[spatial_id] = Value::Dictionary(spatial);
    let mut encoded = Vec::new();
    archive.to_writer_binary(&mut encoded)?;
    Ok(encoded)
}

fn replace(objects: &mut Vec<Value>, dictionary: &mut Dictionary, key: &str, value: Value, indirect: bool) {
    let value = if indirect {
        let index = objects.len();
        objects.push(value);
        Value::Uid(Uid::new(index as u64))
    } else {
        value
    };
    dictionary.insert(key.into(), value);
}

/// Append editable strokes in document coordinates, keeping other ZIP entries intact.
pub fn append_ink(input: &Path, output: &Path, strokes: &[Stroke]) -> Result<()> {
    ensure!((1..=256).contains(&strokes.len()), "Provide 1 to 256 strokes");
    ensure!(strokes.iter().map(|stroke| stroke.points.len()).sum::<usize>() <= 20_000,
        "Append at most 20,000 points");
    let mut ink = Ink::default();
    for stroke in strokes {
        check_points(&stroke.points)?;
        let (style, color) = if stroke.highlighter { (4, [255, 255, 0, 107]) } else { (3, [0, 0, 0, 255]) };
        ink.stroke(&polyline(&stroke.points), stroke.width, stroke.color.unwrap_or(color), style, stroke_uuid()?)?;
    }
    let mut original = ZipArchive::new(File::open(input)?)?;
    ensure!(original.len() <= 20_000, "Too many note entries");
    let mut entries = HashSet::new();
    let mut session = None;
    for index in 0..original.len() {
        let mut file = original.by_index(index)?;
        let name = file.name()?;
        ensure!(!file.is_symlink() && file.enclosed_name().is_some() && !name.contains(['\\', '\0'])
            && entries.insert(name.to_string()), "Invalid or duplicate note entry");
        ensure!(name != "noteBundle", "This note format does not support imported ink editing");
        if name.rsplit('/').next() == Some("Session.plist") {
            ensure!(session.is_none(), "Multiple sessions in the same archive");
            ensure!(file.size() <= 64 * 1024 * 1024, "Session metadata exceeds 64 MiB");
            let mut bytes = Vec::new();
            (&mut file).take(64 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
            ensure!(bytes.len() as u64 == file.size(), "Unexpected session size");
            session = Some((index, edit_session(&bytes, &ink)?));
        }
    }
    let (session, bytes) = session.context("No editable legacy session in this note")?;
    let parent = output.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut staging = tempfile::NamedTempFile::new_in(parent)?;
    let mut writer = ZipWriter::new(staging.as_file_mut());
    for index in 0..original.len() {
        let file = original.by_index(index)?;
        if index == session {
            writer.start_file(file.name()?.into_owned(), SimpleFileOptions::default())?;
            writer.write_all(&bytes)?;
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
    getrandom::fill(&mut bytes).map_err(|error| anyhow::anyhow!("Generate stroke identifier: {error}"))?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(bytes)
}
