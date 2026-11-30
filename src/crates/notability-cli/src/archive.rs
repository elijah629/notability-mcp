use crate::plist::{Node, Tree};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs::File, io::Read, path::Path};
use zip::ZipArchive;

pub struct Keyed<'a> {
    pub objects: Node<'a>,
    pub root: Node<'a>,
}

impl<'a> Keyed<'a> {
    pub fn open(tree: &'a Tree) -> Result<Self> {
        let archive = tree.root();
        let objects = archive.get("$objects").context("missing keyed objects")?;
        let top = archive.get("$top").context("missing keyed root")?;
        let root_index = top.get("$0").or_else(|| top.get("root"));
        let root = root_index
            .and_then(Node::uid)
            .and_then(|i| objects.at(i.try_into().ok()?))
            .context("invalid keyed root reference")?;
        Ok(Self { objects, root })
    }

    pub fn resolve(&self, node: Node<'a>) -> Option<Node<'a>> {
        match node.uid() {
            Some(0) => None,
            Some(index) => self.objects.at(index.try_into().ok()?),
            None => Some(node),
        }
    }

    pub fn get(&self, node: Node<'a>, key: &str) -> Option<Node<'a>> {
        if let Some(value) = node.get(key) {
            return self.resolve(value);
        }
        if let Some(keys) = node.get("NS.keys") {
            let values = node.get("NS.objects")?;
            for (k, value) in keys.items().zip(values.items()) {
                if self.resolve(k).and_then(Node::string) == Some(key) {
                    return self.resolve(value);
                }
            }
        }
        for index in 0.. {
            let name = node.get(&format!("NS.key.{index}"))?;
            if self.resolve(name).and_then(Node::string) == Some(key) {
                return self.resolve(node.get(&format!("NS.object.{index}"))?);
            }
        }
        None
    }

    pub fn array(&self, node: Node<'a>) -> Vec<Node<'a>> {
        if node.get("NS.object.0").is_some() {
            return (0..)
                .map_while(|i| node.get(&format!("NS.object.{i}")))
                .filter_map(|v| self.resolve(v))
                .collect();
        }
        node.get("NS.objects")
            .unwrap_or(node)
            .items()
            .filter_map(|v| self.resolve(v))
            .collect()
    }

    pub fn class(&self, node: Node<'a>) -> Option<&'a str> {
        self.get(node, "$class")?.get("$classname")?.string()
    }

    pub fn string(&self, node: Node<'a>) -> Option<&'a str> {
        node.string()
            .or_else(|| {
                // NSMutableString archives normally use UTF-8 bytes.
                std::str::from_utf8(self.get(node, "NS.bytes")?.data()?).ok()
            })
            .or_else(|| self.get(node, "NS.string")?.string())
    }

    pub fn rich_text(&self) -> Option<Node<'a>> {
        self.get(self.root, "richText")
    }

    pub fn paper_model(&self) -> Option<Node<'a>> {
        self.get(self.root, "NBNoteTakingSessionDocumentPaperLayoutModelKey")
    }

    pub fn text(&self, rich: Node<'a>) -> Option<&'a str> {
        if let Some(backing) = self
            .get(rich, "NBAttributedBackingString")
            .and_then(|v| self.get(v, "NBAttributedBackingStringCodingKey"))
            .and_then(|v| self.get(v, "stringKey"))
            .and_then(|v| self.string(v))
            .filter(|v| !v.is_empty())
        {
            return Some(backing);
        }
        self.string(self.get(self.get(rich, "attributedString")?, "stringKey")?)
    }
}

pub struct Note {
    zip: ZipArchive<File>,
    pub prefix: String,
    pub session: Tree,
}

impl Note {
    pub fn open(path: &Path) -> Result<Self> {
        let mut zip = ZipArchive::new(File::open(path)?)?;
        let sessions = zip
            .file_names()
            .filter(|name| *name == "Session.plist" || name.ends_with("/Session.plist"))
            .collect::<Vec<_>>();
        ensure!(
            sessions.len() == 1,
            "expected exactly one Session.plist, found {}",
            sessions.len()
        );
        let entry = sessions[0].to_owned();
        let prefix = entry.strip_suffix("Session.plist").unwrap().to_owned();
        let bytes = read_member(&mut zip, &entry)?;
        let session = Tree::parse(&bytes).context("Session.plist")?;
        Ok(Self {
            zip,
            prefix,
            session,
        })
    }

    pub fn member(&mut self, name: &str) -> Result<Vec<u8>> {
        read_member(&mut self.zip, &format!("{}{name}", self.prefix))
    }

    pub fn member_names(&self) -> BTreeSet<String> {
        self.zip
            .file_names()
            .filter_map(|name| name.strip_prefix(&self.prefix))
            .filter(|name| !name.is_empty() && !name.ends_with('/'))
            .map(str::to_owned)
            .collect()
    }
}

fn read_member(zip: &mut ZipArchive<File>, name: &str) -> Result<Vec<u8>> {
    let entry = zip
        .by_name(name)
        .with_context(|| format!("missing archive member {name}"))?;
    let limit = 256 * 1024 * 1024;
    ensure!(entry.size() <= limit, "archive member too large: {name}");
    let mut bytes = Vec::new();
    entry.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "archive member too large: {name}"
    );
    Ok(bytes)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stroke {
    pub layer: usize,
    pub index: usize,
    pub uuid: Option<String>,
    pub points: Vec<[f32; 2]>,
    pub width: Option<f32>,
    pub color: Option<[u8; 4]>,
    pub style: Option<u8>,
}

fn uuid(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn strokes(keyed: &Keyed<'_>, spatial: Node<'_>, layer: usize) -> Result<Vec<Stroke>> {
    let count = keyed
        .get(spatial, "numcurves")
        .and_then(Node::int)
        .context("missing numcurves")?;
    let count = usize::try_from(count)?;
    let bytes = |key| {
        keyed
            .get(spatial, key)
            .and_then(Node::data)
            .unwrap_or_default()
    };
    let lengths = bytes("curvesnumpoints");
    let points = bytes("curvespoints");
    let widths = bytes("curveswidth");
    let colors = bytes("curvescolors");
    let styles = bytes("curvesstyles");
    let uuids = bytes("curveUUIDs");
    ensure!(
        lengths.len() == count.checked_mul(4).context("curve count overflow")?,
        "curve count differs from point counts"
    );
    let mut cursor = 0usize;
    let mut result = Vec::with_capacity(count);
    for (index, chunk) in lengths.as_chunks::<4>().0.iter().enumerate() {
        let length = u32::from_le_bytes(*chunk) as usize;
        let end = cursor
            .checked_add(length.checked_mul(8).context("point count overflow")?)
            .context("point offset overflow")?;
        let xy = points
            .get(cursor..end)
            .context("incomplete curve point buffer")?;
        cursor = end;
        let points = xy
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| {
                [
                    f32::from_le_bytes(v[..4].try_into().unwrap()),
                    f32::from_le_bytes(v[4..].try_into().unwrap()),
                ]
            })
            .collect::<Vec<_>>();
        ensure!(
            points.iter().flatten().all(|v| v.is_finite()),
            "stroke {index} has a non-finite point"
        );
        let width = widths
            .get(index * 4..index * 4 + 4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .filter(|v| v.is_finite() && *v > 0.0);
        result.push(Stroke {
            layer,
            index,
            points,
            width,
            uuid: uuids.get(index * 16..index * 16 + 16).map(uuid),
            color: colors
                .get(index * 4..index * 4 + 4)
                .map(|v| v.try_into().unwrap()),
            style: styles.get(index).copied(),
        });
    }
    ensure!(cursor == points.len(), "unexpected trailing curve points");
    Ok(result)
}

pub fn root_spatial<'a>(keyed: &Keyed<'a>, rich: Node<'a>) -> Option<Node<'a>> {
    let overlay = keyed.get(rich, "Handwriting Overlay")?;
    keyed.get(overlay, "SpatialHash")
}
