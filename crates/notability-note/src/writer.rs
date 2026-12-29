use crate::{archive::Tree, handwriting_seed::Seeds};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

type Point = [f32; 2];
type Color = [u8; 4];
const BLACK: Color = [0, 0, 0, 255];

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub title: String,
    #[serde(default)]
    paper: Paper,
    pub pages: Vec<Page>,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Paper {
    #[default]
    Letter,
    A4,
    LetterLandscape,
    A4Landscape,
}

impl Paper {
    fn spec(self) -> (f32, f32, &'static str, &'static str, &'static str) {
        match self {
            Self::Letter => (610.0, 610.0 * 792.0 / 612.0, "letter", "portrait", "Letter"),
            Self::A4 => (593.33, 593.33 * 297.0 / 210.0, "a4", "portrait", "A4"),
            Self::LetterLandscape => (
                610.0,
                610.0 * 612.0 / 792.0,
                "letter",
                "landscape",
                "Letter",
            ),
            Self::A4Landscape => (593.33, 593.33 * 210.0 / 297.0, "a4", "landscape", "A4"),
        }
    }
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Page {
    background: Option<PdfBackground>,
    #[serde(default)]
    pub objects: Vec<Object>,
}

impl Page {
    pub fn set_pdf_background(&mut self, pdf: std::path::PathBuf, page: u32) -> Result<()> {
        ensure!(
            self.background.is_none(),
            "Source PDF conflicts with an explicit background"
        );
        self.background = Some(PdfBackground { pdf, page });
        Ok(())
    }
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct PdfBackground {
    pdf: std::path::PathBuf,
    page: u32,
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Object {
    Stroke {
        points: Vec<Point>,
        #[serde(default)]
        cubic: bool,
        #[serde(default = "pen")]
        width: f32,
        color: Option<Color>,
        #[serde(default)]
        highlighter: bool,
    },
    Line {
        from: Point,
        to: Point,
        #[serde(default = "pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
    },
    Rectangle {
        at: Point,
        size: Point,
        #[serde(default = "pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
    },
    Circle {
        center: Point,
        radius: f32,
        #[serde(default = "pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
    },
    Ellipse {
        at: Point,
        size: Point,
        #[serde(default = "pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
    },
    Polygon {
        points: Vec<Point>,
        #[serde(default = "pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
    },
    Image {
        at: Point,
        size: Point,
        file: std::path::PathBuf,
    },
    Text {
        at: Point,
        text: String,
        #[serde(default = "font")]
        font: String,
        #[serde(default = "font_size")]
        size: f32,
        #[serde(default = "black")]
        color: Color,
        box_size: Option<Point>,
    },
    Latex {
        at: Point,
        latex: String,
        #[serde(default = "font_size")]
        size: f32,
        #[serde(default = "black")]
        color: Color,
        box_size: Option<Point>,
    },
    Handwriting {
        at: Point,
        text: String,
        #[serde(default = "hand_size")]
        size: f32,
        #[serde(default = "hand_pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
        /// Optional base seed; the handwriting object and segment positions select distinct variations.
        seed: Option<u64>,
        style: Option<String>,
    },
    HandwrittenLatex {
        at: Point,
        latex: String,
        #[serde(default = "hand_size")]
        size: f32,
        #[serde(default = "hand_pen")]
        width: f32,
        #[serde(default = "black")]
        color: Color,
        /// Optional base seed; the handwriting object and segment positions select distinct variations.
        seed: Option<u64>,
        style: Option<String>,
    },
}

pub(crate) fn pen() -> f32 {
    1.6
}
fn hand_pen() -> f32 {
    crate::HANDWRITING_PEN
}
fn font_size() -> f32 {
    18.0
}
fn hand_size() -> f32 {
    crate::HANDWRITING_SIZE
}
fn font() -> String {
    "HelveticaNeue".into()
}
fn black() -> Color {
    BLACK
}

fn dict(entries: impl IntoIterator<Item = (&'static str, Tree)>) -> Tree {
    let mut result = Tree::dict();
    for (key, node) in entries {
        result.insert(key, node);
    }
    result
}

fn string(value: &str) -> Result<Tree> {
    Tree::string(value)
}
fn real(value: f32) -> Tree {
    Tree::real(value.into())
}

#[derive(Default)]
struct Encoder {
    objects: Vec<Tree>,
    classes: BTreeMap<&'static str, u64>,
}

impl Encoder {
    fn new() -> Result<Self> {
        Ok(Self {
            objects: vec![string("$null")?],
            classes: BTreeMap::new(),
        })
    }
    fn add(&mut self, node: Tree) -> Tree {
        let index = self.objects.len() as u64;
        self.objects.push(node);
        Tree::uid(index)
    }
    fn class(&mut self, name: &'static str, hierarchy: &[&str]) -> Result<Tree> {
        if let Some(index) = self.classes.get(name) {
            return Ok(Tree::uid(*index));
        }
        let classes = hierarchy
            .iter()
            .map(|v| string(v))
            .collect::<Result<Vec<_>>>()?;
        self.classes.insert(name, self.objects.len() as u64);
        let mut node = dict([("$classname", string(name)?)]);
        if !classes.is_empty() {
            node.insert("$classes", Tree::array(classes));
        }
        if name == "UIColor" {
            node.insert("$classhints", Tree::array([string("NSColor")?]));
        }
        Ok(self.add(node))
    }
    fn object(
        &mut self,
        name: &'static str,
        hierarchy: &[&str],
        fields: impl IntoIterator<Item = (&'static str, Tree)>,
    ) -> Result<Tree> {
        let mut node = dict(fields);
        node.insert("$class", self.class(name, hierarchy)?);
        Ok(self.add(node))
    }
    fn simple(
        &mut self,
        name: &'static str,
        fields: impl IntoIterator<Item = (&'static str, Tree)>,
    ) -> Result<Tree> {
        self.object(name, &[name, "NSObject"], fields)
    }
    fn value(&mut self, value: &str) -> Result<Tree> {
        Ok(self.add(string(value)?))
    }
    fn array(&mut self, values: Vec<Tree>) -> Result<Tree> {
        self.object(
            "NSMutableArray",
            &["NSMutableArray", "NSArray", "NSObject"],
            [("NS.objects", Tree::array(values))],
        )
    }
    fn immutable_array(&mut self, values: Vec<Tree>) -> Result<Tree> {
        self.object(
            "NSArray",
            &["NSArray", "NSObject"],
            [("NS.objects", Tree::array(values))],
        )
    }
    fn map(&mut self, entries: impl IntoIterator<Item = (&'static str, Tree)>) -> Result<Tree> {
        self.dictionary(entries, true)
    }
    fn dictionary(
        &mut self,
        entries: impl IntoIterator<Item = (&'static str, Tree)>,
        mutable: bool,
    ) -> Result<Tree> {
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for (key, value) in entries {
            keys.push(self.value(key)?);
            values.push(value);
        }
        self.object(
            if mutable {
                "NSMutableDictionary"
            } else {
                "NSDictionary"
            },
            if mutable {
                &["NSMutableDictionary", "NSDictionary", "NSObject"]
            } else {
                &["NSDictionary", "NSObject"]
            },
            [
                ("NS.keys", Tree::array(keys)),
                ("NS.objects", Tree::array(values)),
            ],
        )
    }
    fn mutable_string(&mut self, text: &str) -> Result<Tree> {
        self.object(
            "NSMutableString",
            &["NSMutableString", "NSString", "NSObject"],
            [("NS.bytes", Tree::data(text.as_bytes()))],
        )
    }
    fn finish(self, root: Tree, name: &str, key: &'static str) -> Result<Vec<u8>> {
        dict([
            ("$archiver", string(name)?),
            ("$version", Tree::int(100000)),
            ("$objects", Tree::array(self.objects)),
            ("$top", dict([(key, root)])),
        ])
        .encode()
    }
}

fn coord([x, y]: Point) -> String {
    format!("{{{x}, {y}}}")
}
fn number_pair([x, y]: Point) -> Tree {
    Tree::array([real(x), real(y)])
}
fn rgba(color: Color) -> [f32; 4] {
    color.map(|v| f32::from(v) / 255.0)
}
fn color_text(color: Color) -> String {
    rgba(color).map(|v| v.to_string()).join(",")
}

fn native_color(enc: &mut Encoder, color: Color) -> Result<Tree> {
    let [r, g, b, a] = rgba(color);
    enc.simple(
        "UIColor",
        [
            ("UIColorComponentCount", Tree::int(4)),
            ("UIRed", real(r)),
            ("UIGreen", real(g)),
            ("UIBlue", real(b)),
            ("UIAlpha", real(a)),
            ("NSColorSpace", Tree::int(2)),
            ("NSRGB", Tree::data(format!("{r} {g} {b}\0").as_bytes())),
        ],
    )
}

fn offset(points: impl IntoIterator<Item = Point>, y: f32) -> Vec<Point> {
    points
        .into_iter()
        .map(|[x, local_y]| [x, local_y + y])
        .collect()
}

pub(crate) fn polyline(points: &[Point]) -> Vec<Point> {
    let mut cubic = points.first().copied().into_iter().collect::<Vec<_>>();
    for pair in points.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        for t in [1.0 / 3.0, 2.0 / 3.0, 1.0] {
            cubic.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    cubic
}

pub(crate) fn check_points(points: &[Point]) -> Result<()> {
    ensure!(
        !points.is_empty()
            && points
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() < 1e8),
        "invalid coordinates"
    );
    Ok(())
}

fn check_size(size: f32) -> Result<()> {
    ensure!(
        size.is_finite() && size > 0.0 && size <= 100_000.0,
        "expected a positive size"
    );
    Ok(())
}

#[derive(Default)]
pub(crate) struct Ink {
    pub(crate) lengths: Vec<u8>,
    pub(crate) points: Vec<u8>,
    pub(crate) widths: Vec<u8>,
    pub(crate) colors: Vec<u8>,
    pub(crate) styles: Vec<u8>,
    pub(crate) uuids: Vec<u8>,
    pub(crate) widths_by_anchor: Vec<u8>,
    pub(crate) azimuths: Vec<u8>,
    pub(crate) altitude: Vec<u8>,
    shape_indices: Vec<Tree>,
    shape_kinds: Vec<Tree>,
    shapes: Vec<Tree>,
}

impl Ink {
    pub(crate) fn stroke(
        &mut self,
        points: &[Point],
        width: f32,
        color: Color,
        style: u8,
        uuid: [u8; 16],
    ) -> Result<()> {
        check_points(points)?;
        check_size(width)?;
        ensure!(
            (points.len() - 1).is_multiple_of(3),
            "cubic stroke needs one start point and groups of three controls/endpoints"
        );
        self.lengths
            .extend(u32::try_from(points.len())?.to_le_bytes());
        self.points
            .extend(points.iter().flatten().flat_map(|v| v.to_le_bytes()));
        self.widths.extend(width.to_le_bytes());
        self.colors.extend(color);
        self.styles.push(style);
        self.uuids.extend(uuid);
        for _ in 0..=((points.len() - 1) / 3) {
            self.widths_by_anchor.extend(1_f32.to_le_bytes());
            self.azimuths
                .extend([1_f32, 0.0].into_iter().flat_map(f32::to_le_bytes));
            self.altitude
                .extend(std::f32::consts::FRAC_PI_2.to_le_bytes());
        }
        Ok(())
    }
    fn shape(
        &mut self,
        kind: &str,
        bounds: [Point; 2],
        attrs: Tree,
        width: f32,
        color: Color,
        uuid: [u8; 16],
    ) -> Result<()> {
        check_points(&bounds)?;
        check_size(width)?;
        let mut node = attrs;
        node.insert("rect", Tree::array(bounds.map(number_pair)));
        node.insert(
            "appearance",
            dict([
                ("style", Tree::int(3)),
                ("strokeWidth", real(width)),
                (
                    "strokeColor",
                    dict([("rgba", Tree::array(rgba(color).map(real)))]),
                ),
            ]),
        );
        node.insert("options", Tree::int(0));
        node.insert("uuid", Tree::data(&uuid));
        self.shape_indices.push(Tree::int(i64::try_from(
            self.styles.len() + self.shapes.len(),
        )?));
        self.shape_kinds.push(string(kind)?);
        self.shapes.push(node);
        Ok(())
    }
    fn spatial(self, enc: &mut Encoder) -> Result<Tree> {
        let groups = enc.array(vec![])?;
        let bezier = enc.map([])?;
        let opts = vec![0; self.styles.len() * 8];
        let mut fields = vec![
            (
                "numcurves",
                enc.add(Tree::int(self.styles.len().try_into()?)),
            ),
            (
                "numpoints",
                enc.add(Tree::int((self.points.len() / 8).try_into()?)),
            ),
            (
                "numfractionalwidths",
                enc.add(Tree::int((self.widths_by_anchor.len() / 4).try_into()?)),
            ),
            ("groupsArrays", groups),
            ("bezierPathsDataDictionary", bezier),
        ];
        for (key, value) in [
            ("curvesnumpoints", &self.lengths),
            ("curvespoints", &self.points),
            ("curveswidth", &self.widths),
            ("curvescolors", &self.colors),
            ("curvesstyles", &self.styles),
            ("curveUUIDs", &self.uuids),
            ("options", &opts),
            ("curvesfractionalwidths", &self.widths_by_anchor),
            ("curvesforces", &self.widths_by_anchor),
            ("curvesazimuthunitvector", &self.azimuths),
            ("curvesaltitudeangles", &self.altitude),
        ] {
            fields.push((key, Tree::data(value)));
        }
        if !self.shapes.is_empty() {
            let packed = dict([
                ("shapes", Tree::array(self.shapes)),
                ("indices", Tree::array(self.shape_indices)),
                ("kinds", Tree::array(self.shape_kinds)),
            ])
            .encode()?;
            fields.push(("shapes", Tree::data(&packed)));
        }
        enc.object("InkedSpatialHash", &[], fields)
    }
}

fn bounds(points: &[Point], width: f32) -> Result<[Point; 2]> {
    check_points(points)?;
    let mut lo = points[0];
    let mut hi = points[0];
    for p in points {
        for i in 0..2 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    Ok([
        [lo[0] - width / 2.0, lo[1] - width / 2.0],
        [hi[0] - lo[0] + width, hi[1] - lo[1] + width],
    ])
}

fn shape_box(
    ink: &mut Ink,
    kind: &str,
    at: Point,
    size: Point,
    width: f32,
    color: Color,
    uuid: [u8; 16],
) -> Result<()> {
    check_size(size[0])?;
    check_size(size[1])?;
    let [x, y] = at;
    let [w, h] = size;
    let corners = [[x, y + h], [x + w, y + h], [x + w, y], [x, y]];
    let corners_tree = Tree::array(corners.map(number_pair));
    let attrs = if kind == "rectangle" {
        dict([("points", corners_tree), ("isClosed", Tree::boolean(true))])
    } else {
        dict([("rotatedRect", dict([("corners", corners_tree)]))])
    };
    ink.shape(kind, bounds(&corners, width)?, attrs, width, color, uuid)
}

fn formatted(
    enc: &mut Encoder,
    text: &str,
    font: &str,
    size: f32,
    color: Color,
    extras: Vec<(&'static str, Tree)>,
) -> Result<Tree> {
    let mut ranges = Vec::new();
    if !text.is_empty() {
        let font = enc.value(font)?;
        let size = enc.add(real(size));
        let font = enc.map([("NSFontNameAttribute", font), ("NSFontSizeAttribute", size)])?;
        let range = enc.value(&format!("{{0, {}}}", text.encode_utf16().count()))?;
        let cross = enc.value(&color_text(color))?;
        let color = native_color(enc, color)?;
        let other = enc.map([])?;
        ranges.push(enc.map([
            ("subRangeFontKey", font),
            ("subRangeRangeKey", range),
            ("subRangeColorCrossPlatformKey", cross),
            ("subRangeColorKey", color),
            ("subRangeOtherAttributesKey", other),
        ])?);
    }
    let ranges = enc.array(ranges)?;
    let range_index = ranges.uid_value();
    let plain = enc.value(text)?;
    let mutable = enc.mutable_string(text)?;
    let legacy = enc.map([("stringKey", plain), ("subRangesKey", ranges)])?;
    let attributed = enc.map([
        ("stringKey", mutable),
        ("subRangesKey", Tree::uid(range_index)),
    ])?;
    let attr_index = enc.objects.len() as u64 - 1;
    let backing = enc.simple(
        "NBAttributedString",
        [
            ("NBAttributedBackingStringCodingKey", attributed),
            ("NBAttributedLayoutStringCodingKey", Tree::uid(attr_index)),
        ],
    )?;
    let mut fields = vec![
        ("formatVersion", Tree::int(5)),
        ("formattedStringTextAlignmentKey", Tree::int(0)),
        ("attributedString", legacy),
        ("NBAttributedBackingString", backing),
    ];
    fields.extend(extras);
    enc.simple("FormattedString", fields)
}

fn paper_attributes(enc: &mut Encoder, paper: Paper) -> Result<Tree> {
    paper_attributes_with_background(enc, paper, false)
}

fn paper_attributes_with_background(
    enc: &mut Encoder,
    paper: Paper,
    background: bool,
) -> Result<Tree> {
    let (_, _, name, orientation, _) = paper.spec();
    let identifier = enc.value(if background { "Legacy:13" } else { "Legacy:0" })?;
    let name = enc.value(name)?;
    let orientation = enc.value(orientation)?;
    let behavior = enc.value("staticWidth")?;
    let lines = enc.value("No Lines")?;
    enc.simple(
        "GLModel.PaperAttributes",
        [
            ("paperIdentifier", identifier),
            ("paperSize", name),
            ("paperOrientation", orientation),
            ("paperSizingBehavior", behavior),
            ("lineStyle2", lines),
            ("drawRotatedForOrientation", Tree::boolean(true)),
            ("alignsTextToLines", Tree::boolean(false)),
        ],
    )
}

struct Media {
    at: Point,
    size: Point,
    font_size: f32,
    color: Color,
    uuid: [u8; 16],
    z: usize,
}

impl Media {
    fn fields(&self, enc: &mut Encoder) -> Result<Vec<(&'static str, Tree)>> {
        check_points(&[self.at])?;
        check_size(self.size[0])?;
        check_size(self.size[1])?;
        check_size(self.font_size)?;
        let id = enc.simple("NSUUID", [("NS.uuidbytes", Tree::data(&self.uuid))])?;
        let assets = enc.mutable_string(&uuid_string(self.uuid))?;
        let indices = enc.array(vec![])?;
        let color = native_color(enc, self.color)?;
        Ok(vec![
            ("UUID", id),
            ("assetsIdKey", assets),
            ("handwritingZIndecesKey", indices),
            ("documentOrigin", enc.value(&coord(self.at))?),
            ("documentContentOrigin", enc.value(&coord(self.at))?),
            ("unscaledContentSize", enc.value(&coord(self.size))?),
            ("zIndex", Tree::int(self.z.try_into()?)),
            ("locked", Tree::boolean(false)),
            ("rotationDegrees", Tree::real(0.0)),
            ("minDimension", Tree::real(8.0)),
            ("maxDimension", Tree::real(1024.0)),
            ("textWrapMode", Tree::int(1)),
            ("cornerMode", Tree::int(1)),
            ("captionFontName", enc.value("HelveticaNeue")?),
            ("captionFontSize", real(self.font_size)),
            ("captionIsUnderlined", Tree::boolean(false)),
            ("captionFieldText", Tree::uid(0)),
            ("captionFontColor", color),
            (
                "captionFontColorCrossPlatform",
                enc.value(&color_text(self.color))?,
            ),
        ])
    }
}

fn uuid_string(uuid: [u8; 16]) -> String {
    uuid.iter()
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

fn package_name(title: &str) -> String {
    let safe: String = title
        .chars()
        .take(96)
        .map(|c| {
            if c.is_control() || matches!(c, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let limit = safe.floor_char_boundary(safe.len().min(120));
    let safe = safe[..limit].trim_matches(|c: char| c == '.' || c.is_whitespace());
    if safe.is_empty() {
        "Notability Document".into()
    } else {
        safe.into()
    }
}

/// Match the invariants used by native Notability exports, not just ZIP CRCs.
/// The renderer accepts more layouts than the iPad importer, so successful PDF
/// conversion is not proof that the native package is safe to publish.
fn validate_generated(path: &Path, folder: &str, pages: usize, pdfs: &[String]) -> Result<()> {
    use plist::Value;
    fn deref<'a>(objects: &'a [Value], value: &'a Value) -> Option<&'a Value> {
        match value.as_uid() {
            Some(uid) => objects.get(usize::try_from(uid.get()).ok()?),
            None => Some(value),
        }
    }
    fn field<'a>(objects: &'a [Value], value: &'a Value, key: &str) -> Option<&'a Value> {
        deref(objects, value.as_dictionary()?.get(key)?)
    }
    fn root<'a>(value: &'a Value, key: &str) -> Option<(&'a [Value], &'a Value)> {
        let archive = value.as_dictionary()?;
        let objects = archive.get("$objects")?.as_array()?;
        Some((
            objects,
            deref(objects, archive.get("$top")?.as_dictionary()?.get(key)?)?,
        ))
    }
    let mut zip = ZipArchive::new(File::open(path)?)?;
    let mut plist = |name: &str| -> Result<Value> {
        let mut file = zip.by_name(&format!("{folder}/{name}"))?;
        ensure!(
            file.size() <= 64 * 1024 * 1024,
            "Generated plist is too large"
        );
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(Value::from_reader(std::io::Cursor::new(bytes))?)
    };
    let session = plist("Session.plist")?;
    let metadata = plist("metadata.plist")?;
    let (objects, doc) = root(&session, "$0").context("Generated session root is invalid")?;
    let (meta, info) = root(&metadata, "root").context("Generated metadata root is invalid")?;
    ensure!(
        field(objects, doc, "packagePath").and_then(Value::as_string) == Some(folder)
            && field(meta, info, "notePackagePath").and_then(Value::as_string) == Some(folder),
        "Generated package path does not match its archive folder"
    );
    let rich = field(objects, doc, "richText").context("Missing rich text store")?;
    let paper = field(
        objects,
        doc,
        "NBNoteTakingSessionDocumentPaperLayoutModelKey",
    )
    .context("Missing native paper layout")?;
    let entries = |value| {
        field(objects, value, "pageLayoutArray")
            .and_then(|layout| field(objects, layout, "NS.objects"))
            .and_then(Value::as_array)
            .map(Vec::as_slice)
    };
    let rich_pages = entries(rich).context("Missing rich page layout")?;
    let paper_pages = entries(paper).context("Missing paper page layout")?;
    ensure!(
        rich_pages.len() == pages && paper_pages.len() == pages,
        "Generated page count does not match input"
    );
    let layout_keys = |value| {
        deref(objects, value)
            .and_then(|v| field(objects, v, "NS.keys"))
            .and_then(Value::as_array)
    };
    for row in paper_pages {
        let keys = layout_keys(row).context("Invalid paper page descriptor")?;
        ensure!(
            !keys
                .iter()
                .any(|k| deref(objects, k).and_then(Value::as_string)
                    == Some("kPageLayoutPDFFileKey")),
            "Paper layout must not contain PDF objects"
        );
    }
    let ink = field(objects, rich, "Handwriting Overlay")
        .and_then(|overlay| field(objects, overlay, "SpatialHash"))
        .and_then(Value::as_dictionary)
        .context("Missing native ink store")?;
    for key in [
        "curvespoints",
        "curvesnumpoints",
        "curvesstyles",
        "curveswidth",
        "curvescolors",
        "curveUUIDs",
        "options",
        "curvesfractionalwidths",
        "curvesforces",
        "curvesazimuthunitvector",
        "curvesaltitudeangles",
    ] {
        ensure!(
            ink.get(key).and_then(Value::as_data).is_some(),
            "Native ink requires inline bytes: {key}"
        );
    }
    let size = |key| {
        ink.get(key)
            .and_then(|v| deref(objects, v))
            .and_then(Value::as_unsigned_integer)
            .and_then(|n| usize::try_from(n).ok())
            .context("Missing generated ink count")
    };
    let (curves, points, anchors) = (
        size("numcurves")?,
        size("numpoints")?,
        size("numfractionalwidths")?,
    );
    for (key, count, stride) in [
        ("curvesnumpoints", curves, 4),
        ("curvespoints", points, 8),
        ("curveswidth", curves, 4),
        ("curvescolors", curves, 4),
        ("curvesstyles", curves, 1),
        ("curveUUIDs", curves, 16),
        ("options", curves, 8),
        ("curvesfractionalwidths", anchors, 4),
        ("curvesforces", anchors, 4),
        ("curvesazimuthunitvector", anchors, 8),
        ("curvesaltitudeangles", anchors, 4),
    ] {
        ensure!(
            ink.get(key).and_then(Value::as_data).map(<[u8]>::len) == count.checked_mul(stride),
            "Native ink field has the wrong length: {key}"
        );
    }
    for filename in pdfs {
        let mut file = zip.by_name(&format!("{folder}/PDFs/{filename}"))?;
        let mut header = [0; 5];
        file.read_exact(&mut header)?;
        ensure!(&header == b"%PDF-", "Invalid embedded PDF");
    }
    Ok(())
}

pub fn make(
    doc: &Document,
    output: &Path,
    asset_path: impl Fn(&Path) -> Result<std::path::PathBuf>,
    generate: impl Fn(&str, bool, Option<&str>, Seeds) -> Result<Vec<Vec<Point>>>,
) -> Result<()> {
    ensure!(
        !doc.title.trim().is_empty() && !doc.title.contains('\0'),
        "title must be nonempty"
    );
    ensure!(
        (1..=1000).contains(&doc.pages.len()),
        "provide 1 to 1000 pages"
    );
    ensure!(
        output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("note")),
        "output must end in .note"
    );
    let seed = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let mut counter = 0;
    let mut next_id = || {
        counter += 1_u64;
        let hash = Sha256::digest(format!("{seed}:{}:{counter}", std::process::id()));
        let mut bytes: [u8; 16] = hash[..16].try_into().unwrap();
        bytes[6] = (bytes[6] & 0x0f) | 0x40;
        bytes[8] = (bytes[8] & 0x3f) | 0x80;
        bytes
    };
    let doc_uuid = next_id();
    let package_name = package_name(&doc.title);
    let mut enc = Encoder::new()?;
    let mut ink = Ink::default();
    let mut media = Vec::new();
    let mut files = BTreeMap::<String, Vec<u8>>::new();
    let mut pdfs = BTreeMap::<std::path::PathBuf, (String, u64)>::new();
    let mut layouts = Vec::new();
    let mut paper_layouts = Vec::new();
    let mut y_offset = 0.0;
    let mut handwriting_index = 0;
    let mut random_base = None;
    let (page_width, page_height, _, _, device) = doc.paper.spec();
    for (page_index, page) in doc.pages.iter().enumerate() {
        let page_number = enc.add(Tree::int((page_index + 1).try_into()?));
        let no = enc.add(Tree::boolean(false));
        let mut layout = vec![
            ("kPageLayoutDocumentPageNumberKey", page_number),
            ("kPageLayoutPageIsBookmarkedKey", no),
        ];
        let height = if let Some(background) = &page.background {
            let path = asset_path(&background.pdf)?
                .canonicalize()
                .context("find PDF background")?;
            if !pdfs.contains_key(&path) {
                let bytes = fs::read(&path)?;
                let name = format!("{}.pdf", uuid_string(next_id()));
                ensure!(bytes.starts_with(b"%PDF-"), "background must be a PDF");
                let filename = enc.value(&name)?;
                let highlights = enc.immutable_array(vec![])?;
                let version = enc.add(Tree::int(2));
                let content = enc.add(Tree::int(1));
                let kind = enc.add(Tree::int(0));
                let pdf = enc.simple(
                    "PDFFile",
                    [
                        ("pdfFileName", filename),
                        ("version", version),
                        ("contentBoxVersion", content),
                        ("highlights", highlights),
                        ("type", kind),
                    ],
                )?;
                files.insert(format!("PDFs/{name}"), bytes);
                pdfs.insert(path.clone(), (name, pdf.uid_value()));
            }
            let (name, index) = &pdfs[&path];
            let height = page_width * crate::assets::pdf_aspect(&path, background.page)?;
            layout.extend([
                ("kPageLayoutPDFFileNameKey", enc.value(name)?),
                (
                    "kPageLayoutPDFPageNumberKey",
                    enc.add(Tree::int(i64::from(background.page))),
                ),
                (
                    "kPageLayoutPDFIsOriginalPageKey",
                    enc.add(Tree::boolean(true)),
                ),
                ("kPageLayoutPDFFileKey", Tree::uid(*index)),
            ]);
            height
        } else {
            page_height
        };
        let paper_layout = layout
            .iter()
            .filter(|(key, _)| *key != "kPageLayoutPDFFileKey")
            .map(|(key, value)| (*key, Tree::uid(value.uid_value())));
        paper_layouts.push(enc.dictionary(paper_layout, false)?);
        layouts.push(enc.map(layout)?);
        let at = |[x, y]: Point| [x, y + y_offset];
        for (object_index, object) in page.objects.iter().enumerate() {
            let mut write_object = || -> Result<()> {
                let uid = next_id();
                match object {
                    Object::Stroke {
                        points,
                        cubic,
                        width,
                        color,
                        highlighter,
                    } => {
                        let points = if *cubic {
                            points.clone()
                        } else {
                            polyline(points)
                        };
                        let (style, default_color) = if *highlighter {
                            (4, [255, 255, 0, 107])
                        } else {
                            (3, BLACK)
                        };
                        ink.stroke(
                            &offset(points, y_offset),
                            *width,
                            color.unwrap_or(default_color),
                            style,
                            uid,
                        )?;
                    }
                    Object::Line {
                        from,
                        to,
                        width,
                        color,
                    } => {
                        let points = [at(*from), at(*to)];
                        let attrs = dict([
                            ("startPt", number_pair(points[0])),
                            ("endPt", number_pair(points[1])),
                        ]);
                        ink.shape("line", bounds(&points, *width)?, attrs, *width, *color, uid)?;
                    }
                    Object::Rectangle {
                        at: origin,
                        size,
                        width,
                        color,
                    } => {
                        shape_box(
                            &mut ink,
                            "rectangle",
                            at(*origin),
                            *size,
                            *width,
                            *color,
                            uid,
                        )?;
                    }
                    Object::Circle {
                        center,
                        radius,
                        width,
                        color,
                    } => {
                        check_size(*radius)?;
                        shape_box(
                            &mut ink,
                            "circle",
                            at([center[0] - radius, center[1] - radius]),
                            [radius * 2.0; 2],
                            *width,
                            *color,
                            uid,
                        )?;
                    }
                    Object::Ellipse {
                        at: origin,
                        size,
                        width,
                        color,
                    } => {
                        shape_box(&mut ink, "ellipse", at(*origin), *size, *width, *color, uid)?;
                    }
                    Object::Polygon {
                        points,
                        width,
                        color,
                    } => {
                        ensure!(points.len() >= 3, "polygon needs at least three points");
                        let points = offset(points.iter().copied(), y_offset);
                        ink.shape(
                            "polygon",
                            bounds(&points, *width)?,
                            dict([
                                (
                                    "points",
                                    Tree::array(points.iter().copied().map(number_pair)),
                                ),
                                ("isClosed", Tree::boolean(true)),
                            ]),
                            *width,
                            *color,
                            uid,
                        )?;
                    }
                    Object::Image {
                        at: origin,
                        size,
                        file,
                    } => {
                        let bytes = fs::read(asset_path(file)?).context("read image asset")?;
                        let codec = crate::assets::asset_image(&bytes)
                            .context("unsupported image encoding; supply PNG or JPEG")?;
                        ensure!(matches!(codec, "png" | "jpeg"), "supply PNG or JPEG");
                        let file = format!(
                            "Images/{}.{}",
                            uuid_string(uid),
                            if codec == "jpeg" { "jpg" } else { "png" }
                        );
                        let snapshot_path = enc.value(&file)?;
                        let snapshot = enc.simple(
                            "GLSnapshot",
                            [
                                ("relativePath", snapshot_path),
                                ("saveAsJPEG", Tree::boolean(codec == "jpeg")),
                                ("imageIsMissing", Tree::boolean(false)),
                            ],
                        )?;
                        let mut fields = Media {
                            at: at(*origin),
                            size: *size,
                            font_size: 12.0,
                            color: BLACK,
                            uuid: uid,
                            z: media.len() + ink.styles.len() + ink.shapes.len(),
                        }
                        .fields(&mut enc)?;
                        let transparent = native_color(&mut enc, [0, 0, 0, 0])?;
                        let black = native_color(&mut enc, BLACK)?;
                        let rect = enc.value("{{0, 0}, {0, 0}}")?;
                        let clear = enc.value("0,0,0,0")?;
                        let black_text = enc.value("0,0,0,1")?;
                        let image = enc.object(
                            "ImageObject",
                            &["ImageObject", "DrawObject", "NSObject"],
                            [
                                ("kImageObjectSnapshotKey", snapshot),
                                ("fillColorCrossPlatform", clear),
                                ("fillColor", transparent),
                                ("strokeColorCrossPlatform", black_text),
                                ("strokeColor", black),
                                ("rect", rect),
                                ("strokeAlpha", Tree::real(1.0)),
                                ("strokeWidth", Tree::real(1.0)),
                                ("fillAlpha", Tree::real(1.0)),
                            ],
                        )?;
                        let primitives = enc.array(vec![])?;
                        let canvas = enc.value("{0, 0}")?;
                        let crop = enc.value(&format!(
                            "{{{{0, 0}}, {}}}",
                            coord(crate::assets::image_size(&bytes).unwrap_or(*size))
                        ))?;
                        let figure = enc.simple(
                            "Figure",
                            [
                                ("kFigurePrimitiveObjectsArrayKey", primitives),
                                ("FigureObjectTypeKey", Tree::int(1)),
                                ("FigureCanvasSizeKey", canvas),
                                ("FigureCropRectKey", crop),
                                ("FigureBackgroundObjectKey", image),
                                ("$0", Tree::uid(0)),
                            ],
                        )?;
                        fields.extend([
                            ("figure", figure),
                            ("isCaptionEnabled", Tree::boolean(false)),
                            ("indexable", Tree::boolean(false)),
                            ("isFlippedHorizontal", Tree::boolean(false)),
                            ("isFlippedVertical", Tree::boolean(false)),
                        ]);
                        media.push(enc.object(
                            "ImageMediaObject",
                            &["ImageMediaObject", "GenericMediaObject", "NSObject"],
                            fields,
                        )?);
                        files.insert(file, bytes);
                    }
                    Object::Text {
                        at: origin,
                        text,
                        font,
                        size,
                        color,
                        box_size,
                    } => {
                        ensure!(!text.trim().is_empty(), "text is empty");
                        let lines = text.lines().count().max(1);
                        let width = text
                            .lines()
                            .map(|line| line.chars().count())
                            .max()
                            .unwrap_or(1) as f32
                            * size
                            * 0.62
                            + 8.0;
                        let frame = Media {
                            at: at(*origin),
                            size: box_size
                                .unwrap_or([width.max(8.0), lines as f32 * size * 1.3 + 6.0]),
                            font_size: *size,
                            color: *color,
                            uuid: uid,
                            z: media.len() + ink.styles.len() + ink.shapes.len(),
                        };
                        let mut fields = frame.fields(&mut enc)?;
                        let store = formatted(&mut enc, text, font, *size, *color, vec![])?;
                        fields.extend([
                            ("textStore", store),
                            ("paperIndex", Tree::int(-1)),
                            ("lineStyle", Tree::int(0)),
                            (
                                "kCanvasMediaObjectPaperAttributes",
                                paper_attributes(&mut enc, doc.paper)?,
                            ),
                        ]);
                        media.push(enc.object(
                            "TextBlockMediaObject",
                            &[
                                "TextBlockMediaObject",
                                "CanvasMediaObject",
                                "GenericMediaObject",
                                "NSObject",
                            ],
                            fields,
                        )?);
                    }
                    Object::Latex {
                        at: origin,
                        latex,
                        size,
                        color,
                        box_size,
                    } => {
                        ensure!(!latex.trim().is_empty(), "LaTeX is empty");
                        let frame = Media {
                            at: at(*origin),
                            size: box_size
                                .unwrap_or_else(|| crate::assets::math_size(latex, *size)),
                            font_size: *size,
                            color: *color,
                            uuid: uid,
                            z: media.len() + ink.styles.len() + ink.shapes.len(),
                        };
                        let mut fields = frame.fields(&mut enc)?;
                        fields.extend([
                            ("latex", enc.value(latex)?),
                            ("color", native_color(&mut enc, *color)?),
                        ]);
                        media.push(enc.object(
                            "Notability.MathMediaObject",
                            &[
                                "Notability.MathMediaObject",
                                "GenericMediaObject",
                                "NSObject",
                            ],
                            fields,
                        )?);
                    }
                    Object::Handwriting {
                        at: origin,
                        text,
                        size,
                        width,
                        color,
                        seed: draw_seed,
                        style,
                    }
                    | Object::HandwrittenLatex {
                        at: origin,
                        latex: text,
                        size,
                        width,
                        color,
                        seed: draw_seed,
                        style,
                    } => {
                        check_size(*size)?;
                        let math = matches!(object, Object::HandwrittenLatex { .. });
                        let base = match (*draw_seed, random_base) {
                            (Some(seed), _) | (None, Some(seed)) => seed,
                            (None, None) => {
                                let seed = Seeds::random_base()?;
                                random_base = Some(seed);
                                seed
                            }
                        };
                        let seeds = Seeds::new(base).for_object(handwriting_index);
                        handwriting_index += 1;
                        let strokes = generate(text, math, style.as_deref(), seeds)?;
                        let [x, y] = at(*origin);
                        for stroke in strokes {
                            let points: Vec<_> = stroke
                                .into_iter()
                                .map(|[u, v]| [x + u * size, y + v * size])
                                .collect();
                            ink.stroke(&polyline(&points), *width, *color, 3, next_id())?;
                        }
                    }
                }
                Ok(())
            };
            write_object()
                .with_context(|| format!("page {}, object {}", page_index + 1, object_index + 1))?;
        }
        y_offset += height;
    }

    let spatial = ink.spatial(&mut enc)?;
    let overlay = enc.simple("HandwritingObject", [("SpatialHash", spatial)])?;
    let layout = enc.array(layouts)?;
    let paper_layout = enc.array(paper_layouts)?;
    let paper = paper_attributes_with_background(&mut enc, doc.paper, !pdfs.is_empty())?;
    let paper_model = enc.object(
        "Notability.NoteDocumentPaperLayoutModel",
        &["NoteDocumentPaperLayoutModel", "NSObject"],
        [
            ("documentPaperAttributes", paper),
            ("pageLayoutArray", paper_layout),
        ],
    )?;
    let device = enc.value(device)?;
    let reflow = enc.object(
        "NBReflowStateLocked",
        &["NBReflowStateLocked", "NBReflowState", "NSObject"],
        [
            ("pageWidthInDocumentCoordsKey", real(page_width)),
            ("nativeLayoutDeviceStringKey", device),
        ],
    )?;
    let pdf_names: Vec<_> = pdfs.values().map(|(name, _)| name.clone()).collect();
    let pdfs = enc.immutable_array(pdfs.into_values().map(|(_, i)| Tree::uid(i)).collect())?;
    let media_objects = enc.immutable_array(media)?;
    let timestamps = enc.map([])?;
    let rich = formatted(
        &mut enc,
        "",
        "HelveticaNeue",
        12.0,
        BLACK,
        vec![
            ("Handwriting Overlay", overlay),
            ("reflowState", reflow),
            ("didBecomeReflowable", Tree::boolean(true)),
            ("pdfFiles", pdfs),
            ("mediaObjects", media_objects),
            ("recordingTimestampString", timestamps),
            ("pageLayoutArray", layout),
        ],
    )?;
    let playback = enc.simple(
        "NBCPEventManager",
        [
            ("NBCPTimeManagerSOAEventUUIDsKey", Tree::data(&[])),
            ("NBCPTimeManagerSOATimestampsKey", Tree::data(&[])),
            ("NBCPTimeManagerSOANumEventsKey", Tree::int(0)),
            ("NBCPTimeManagerSOARecordingIDsKey", Tree::data(&[])),
            ("NBCPTimeManagerSOADurationsKey", Tree::data(&[])),
        ],
    )?;
    let apple_time = (seed as f64 / 1e9) - 978_307_200.0;
    let date = enc.simple("NSDate", [("NS.time", Tree::real(apple_time))])?;
    let name = enc.value(&doc.title)?;
    let package = enc.value(&package_name)?;
    let subject = enc.value("unsortedNotesKey")?;
    let language = enc.value("en_US")?;
    let version = enc.value("15.4")?;
    let tags = enc.value("")?;
    let root = enc.simple(
        "NoteTakingSession",
        [
            ("richText", rich),
            ("name", name),
            ("packagePath", package),
            ("subject", subject),
            ("tags", tags),
            ("creationDate", date),
            ("sessionFormatVersion", Tree::int(9)),
            ("contentPlaybackEventManager", playback),
            (
                "NBNoteTakingSessionDocumentPaperLayoutModelKey",
                paper_model,
            ),
            ("NBNoteTakingSessionBundleVersionNumberKey", version),
            ("NBNoteTakingSessionHandwritingLanguageKey", language),
            ("NBNoteTakingSessionMinorVersionNumberKey", Tree::int(0)),
            ("NBNoteTakingSessionLastUsedFontKey", Tree::uid(0)),
            ("NBPaperMajorVersionNumber", Tree::int(3)),
            ("NBPaperMinorVersionNumber", Tree::int(0)),
            (
                "NBNoteTakingSessionIsHighlighterBehindTextKey",
                Tree::boolean(true),
            ),
            (
                "NBNoteTakingSessionAllowHighlighterConversionKey",
                Tree::boolean(false),
            ),
            ("isReadOnly", Tree::boolean(false)),
        ],
    )?;
    let session = enc.finish(root, "GLKeyedArchiver", "$0")?;
    let mut enc = Encoder::new()?;
    let uuid = enc.value(&uuid_string(doc_uuid))?;
    let title = enc.value(&doc.title)?;
    let path = enc.value(&package_name)?;
    let subject = enc.value("unsortedNotesKey")?;
    let tags = enc.value("")?;
    let products = enc.immutable_array(vec![])?;
    let gallery = enc.immutable_array(vec![])?;
    let changes = enc.map([])?;
    let date = enc.simple("NSDate", [("NS.time", Tree::real(apple_time))])?;
    let date_index = date.uid_value();
    let root = enc.simple(
        "SessionInfo",
        [
            ("uuidKey", uuid),
            ("noteName", title),
            ("notePackagePath", path),
            ("noteSubject", subject),
            ("noteTags", tags),
            ("noteCreationDateKey", date),
            ("noteModifiedDateKey", Tree::uid(date_index)),
            ("noteLastChangeDatePerTypeKey", changes),
            ("associatedProductsKey", products),
            ("galleryPublishHistoryKey", gallery),
            ("noteHasRecordingKey", Tree::boolean(false)),
        ],
    )?;
    let metadata = enc.finish(root, "NSKeyedArchiver", "root")?;
    let recordings = dict([
        ("application version", string("7172")?),
        ("library-format-version", string("1.0")?),
        ("recordings", Tree::dict()),
    ])
    .encode()?;

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = parent.join(format!(".notability-{}.tmp", uuid_string(doc_uuid)));
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        let prefix = format!("{package_name}/");
        let mut zip = ZipWriter::new(file);
        for directory in ["", "Assets/", "Images/", "PDFs/", "Recordings/"] {
            zip.add_directory(format!("{prefix}{directory}"), SimpleFileOptions::default())?;
        }
        files.extend([
            ("Session.plist".into(), session),
            ("metadata.plist".into(), metadata),
            ("Recordings/library.plist".into(), recordings),
        ]);
        for (name, bytes) in files {
            zip.start_file(
                format!("{prefix}{name}"),
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated),
            )?;
            zip.write_all(&bytes)?;
        }
        zip.finish()?.sync_all()?;
        validate_generated(&temporary, &package_name, doc.pages.len(), &pdf_names)?;
        fs::hard_link(&temporary, output)
            .with_context(|| format!("publish {}", output.display()))?;
        Ok(())
    })();
    let cleanup = fs::remove_file(&temporary);
    result?;
    cleanup?;
    Ok(())
}

#[cfg(test)]
mod native_export_tests {
    use super::*;

    #[test]
    fn exported_archive_uses_native_folder_and_inline_ink() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("proof.note");
        let document: Document = serde_json::from_value(serde_json::json!({
            "title": "Algebra / review",
            "pages": [
                {"objects": [{"type":"stroke","points":[[10,20],[30,40],[45,50]]}]},
                {"objects": [{"type":"stroke","points":[[12,21],[31,42]]}]},
            ],
        }))
        .unwrap();
        make(
            &document,
            &path,
            |_| anyhow::bail!("unexpected asset"),
            |_, _, _, _| anyhow::bail!("unexpected inference"),
        )
        .unwrap();
        validate_generated(&path, "Algebra _ review", 2, &[]).unwrap();
        assert!(validate_generated(&path, "Algebra _ review", 1, &[]).is_err());
        assert!(validate_generated(&path, "wrong", 2, &[]).is_err());
        assert!(validate_generated(&path, "Algebra _ review", 2, &["missing.pdf".into()]).is_err());
        assert_eq!(crate::validate_native_ink(&path).unwrap(), 2);

        let mut zip = ZipArchive::new(File::open(path).unwrap()).unwrap();
        let mut bytes = Vec::new();
        zip.by_name("Algebra _ review/Session.plist")
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        let archive: plist::Dictionary = plist::from_bytes(&bytes).unwrap();
        let objects = archive["$objects"].as_array().unwrap();
        let deref = |v: &plist::Value| &objects[v.as_uid().unwrap().get() as usize];
        let root = deref(&archive["$top"].as_dictionary().unwrap()["$0"])
            .as_dictionary()
            .unwrap();
        let text = deref(&root["richText"]).as_dictionary().unwrap();
        assert_eq!(root["sessionFormatVersion"].as_unsigned_integer(), Some(9));
        assert_eq!(text["formatVersion"].as_unsigned_integer(), Some(5));
        assert_eq!(
            text["formattedStringTextAlignmentKey"].as_unsigned_integer(),
            Some(0)
        );
    }

    #[test]
    fn package_paths_are_bounded_and_safe() {
        assert_eq!(package_name(".."), "Notability Document");
        assert_eq!(package_name("../A\\B"), "_A_B");
        assert!(package_name(&"📄".repeat(250)).len() <= 120);
    }
}
