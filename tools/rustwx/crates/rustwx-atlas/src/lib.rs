//! The atlas style: lit ground, true cells or smooth fields, one colour row a product, one page round it.
//! It is chosen with `--style atlas`; without that nothing here runs.
pub mod door;
pub mod draw;
pub mod ground;
pub mod hold;
pub mod look;
pub mod manner;
pub mod page;
pub mod place;
pub mod scene;
pub mod when;
pub use rustwx_radarscreen::{data, geo};
use std::path::PathBuf;

pub const STYLE: &str = "atlas";

/// The map data the style draws on: the ground pack, and the roads of the storm maps where they are at hand. Without a
/// pack the maps stand on the borders and shores every map of this program has, and on the model's own terrain.
pub struct Assets { pub ground: Option<PathBuf>, pub roads: Option<geo::Geo> }
impl Assets {
    pub fn find(ground: Option<PathBuf>) -> Result<Self, String> {
        let asked = ground.or_else(|| std::env::var_os("RUSTWX_GROUND_DIR").filter(|v| !v.is_empty()).map(PathBuf::from));
        // "none" is a way to ask for the maps without a pack.
        let none = asked.as_ref().is_some_and(|p| p.as_os_str() == "none");
        if let Some(p) = asked.as_ref().filter(|p| !none && !p.join("ground.bin").is_file()) { return Err(format!("{}: no ground pack is there (ground.bin, lines.bin, places.tsv)", p.display())) }
        let ground = if none { None } else { asked.or_else(ground::shipped) };
        // The roads lie in the pack, or beside the base map.
        let own = ground.as_ref().map(|g| g.join("usmap.rsgeo")).filter(|p| p.is_file());
        let roads = match own.map_or_else(|| geo::find(None), Ok) { Ok(p) if !none => Some(geo::Geo::read(&p)?), _ => None };
        Ok(Self { ground, roads })
    }
}
