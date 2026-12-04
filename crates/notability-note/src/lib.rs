mod archive;
mod assets;
mod edit;
mod writer;

pub mod handwriting_seed;

pub use edit::{
    Stroke, append_ink, append_ink_copy, copy_native, move_ink_copy, validate_native_ink,
};
pub use writer::{Document, Object, Page, make};

/// Nominal handwriting scale in native page points, common to every renderer.
pub const HANDWRITING_SIZE: f32 = 18.0;
/// Pen width in native page points, independent of the glyph scale.
pub const HANDWRITING_PEN: f32 = 0.92;
