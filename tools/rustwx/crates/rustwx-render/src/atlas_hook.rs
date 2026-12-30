//! A whole other drawing of a finished map, chosen by name (`--style atlas`).
//!
//! Every lane ends in the save path with one finished [`MapRenderRequest`]. A painter installed here is handed that
//! request and gives back the picture. With none installed this is one atomic load and nothing changes.
use crate::georeference::PanelGeoReference;
use crate::request::MapRenderRequest;
use std::sync::OnceLock;

pub trait Painter: Send + Sync {
    /// The terrain of the run whose maps come next, on its grid, in metres. A style without use for it lets it go.
    fn terrain(&self, _nx: usize, _ny: usize, _lat: &[f32], _lon: &[f32], _metres: Vec<f32>) {}
    /// Whether `terrain` has use for it, so that nobody reads it for nothing.
    fn wants_terrain(&self) -> bool { false }
    /// The picture and where it lies on the earth, or `None` for a map this style does not draw; that one is drawn as always.
    fn paint(&self, request: &MapRenderRequest) -> Result<Option<(image::RgbaImage, Option<PanelGeoReference>)>, String>;
    /// The word that tells this product's picture from the ordinary one in a file's name: `next`, or with a style of its
    /// own `next-contours`. Small letters, digits and `-`. `None` where the product keeps the ordinary drawing.
    fn word(&self, _slug: &str) -> Option<String> { None }
    /// The same for a product that is a sheet of several maps, with the sheet's own words.
    fn sheet(&self, _slug: &str, _members: &[MapRenderRequest], _words: SheetWords<'_>) -> Result<Option<(image::RgbaImage, Option<PanelGeoReference>)>, String> { Ok(None) }
}
/// What stands over a sheet and over each of its maps, and the products its maps are.
#[derive(Clone, Copy, Debug)]
pub struct SheetWords<'a> { pub title: &'a str, pub left: &'a str, pub right: &'a str, pub labels: &'a [String], pub slugs: &'a [&'a str] }
static PAINTER: OnceLock<Box<dyn Painter>> = OnceLock::new();
pub fn install(painter: Box<dyn Painter>) -> Result<(), String> { PAINTER.set(painter).map_err(|_| "a style is already installed".to_owned()) }
/// The folder and the name of a product that files itself: `hub_ws` is `hub_ws_look-next` where the style draws it, so that
/// it lies beside the ordinary map and not in its place.
pub fn filed(slug: &str) -> String {
    match painter().and_then(|p| p.word(slug)) { Some(w) => format!("{slug}{MARK}{w}"), None => slug.to_owned() }
}
/// What stands between a product and the word of its look in a file's name (`gpuwm.render_layout.LOOK_MARK`).
pub const MARK: &str = "_look-";
/// A finished PNG that says its look in its head, as the text `Look` behind the size. Whoever names the file reads it there:
/// only the drawing knows which maps of a command were left to the ordinary style.
pub fn signed(png: Vec<u8>, word: &str) -> Vec<u8> {
    const HEAD: usize = 8 + 12 + 13;
    if png.len() < HEAD || word.is_empty() { return png }
    let text = [b"tEXtLook\0", word.as_bytes()].concat();
    let mut sum = flate2::Crc::new();
    sum.update(&text);
    let mut out = Vec::with_capacity(png.len() + text.len() + 8);
    out.extend_from_slice(&png[..HEAD]);
    out.extend_from_slice(&(text.len() as u32 - 4).to_be_bytes());
    out.extend_from_slice(&text);
    out.extend_from_slice(&sum.sum().to_be_bytes());
    out.extend_from_slice(&png[HEAD..]);
    out
}
pub fn painter() -> Option<&'static dyn Painter> { PAINTER.get().map(|p| &**p) }

#[cfg(test)]
mod tests {
    #[test]
    fn a_signed_picture_is_the_same_picture_and_says_its_look() {
        let picture = image::RgbaImage::from_fn(9, 5, |x, y| image::Rgba([x as u8 * 20, y as u8 * 40, 7, 255]));
        let (plain, _) = crate::render::encode_rgba_png_profile_with_options(&picture, &Default::default());
        let signed = super::signed(plain.clone(), "next-contours");
        assert_eq!(image::load_from_memory(&signed).unwrap().to_rgba8(), picture);
        assert_eq!(&signed[33..59], b"\0\0\0\x12tEXtLook\0next-contours");
        assert_eq!(super::signed(plain.clone(), ""), plain);
        // No style is installed here: a product files itself under its own name.
        assert_eq!(super::filed("hub_ws"), "hub_ws");
    }
}
