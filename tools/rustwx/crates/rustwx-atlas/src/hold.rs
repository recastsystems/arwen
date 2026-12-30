//! One scale a run. A row without levels of its own takes them from the values of the first map drawn, and every later
//! map of the product on that grid keeps them, in this process or in another one that names the same folder: without it
//! a loop changed the colour of a value from frame to frame. A quantity that outgrows its scale by more than half (a
//! total that began near zero) gets one wider scale from then on, never a narrower one.
use rustwx_fields::Fit;
use std::collections::HashMap;
use std::sync::Mutex;

/// Where a run keeps its scales: the folder of the ordinary maps' scales, by the same names for the same grids.
pub trait Shelf: Send + Sync {
    /// The name, and behind it the words for the grid.
    fn key(&self, name: &str, lat: &[f32], lon: &[f32], nx: usize, ny: usize) -> String;
    fn read(&self, key: &str) -> Option<String>;
    /// Put it there if nobody has yet; what stands there afterwards.
    fn put(&self, key: &str, text: String) -> String;
}
/// The place of a map in the run: its product and its grid.
pub struct Spot<'a> { pub name: &'a str, pub lat: &'a [f32], pub lon: &'a [f32], pub nx: usize, pub ny: usize }

#[derive(Default)]
pub struct Hold { shelf: Option<Box<dyn Shelf>>, held: Mutex<HashMap<String, Vec<Fit>>> }
impl Hold {
    /// So many scales a product may have in a run. The last one stays, whatever comes.
    const MOST: usize = 12;
    pub fn on(shelf: Box<dyn Shelf>) -> Self { Self { shelf: Some(shelf), held: Mutex::default() } }
    /// The scale of this map. `make` fits one to values; `nothing` says that there is nothing to fit to.
    pub fn fit(&self, at: &Spot, from: &str, values: &[f32], nothing: bool, make: impl Fn(&[f32]) -> Result<Fit, String>) -> Result<Fit, String> {
        let Some(shelf) = self.shelf.as_deref() else { return make(values) };
        let name = format!("look.{}", at.name);
        let first = shelf.key(&name, at.lat, at.lon, at.nx, at.ny);
        // The second one has its number behind the name, before the words for the grid.
        let key = |n: usize| if n == 1 { first.clone() } else { format!("{name}.{n}{}", first.strip_prefix(&name).unwrap_or(&first)) };
        loop {
            let (n, last) = self.newest(shelf, &first, key)?;
            // A scale of another table or of other units is no scale for these values.
            let of_these = |f: &&Fit| f.from == from;
            match last.as_ref().filter(of_these) {
                Some(f) if nothing || n >= Self::MOST || f.serves(values) => return Ok(f.clone()),
                None if nothing || n >= Self::MOST => return make(values),
                _ => {}
            }
            let new = Fit { from: from.to_owned(), ..match last.as_ref().filter(of_these) { Some(f) => make(&f.wider(values))?, None => make(values)? } };
            let text = serde_json::to_string(&new).map_err(|e| e.to_string())?;
            // The one that stands there now is read back, also our own, so that all have the same numbers.
            let back: Fit = serde_json::from_str(&shelf.put(&key(n + 1), text)).map_err(|e| format!("the held scale of {}: {e}", at.name))?;
            let mut held = self.held.lock().map_err(|e| e.to_string())?;
            let l = held.entry(first.clone()).or_default();
            // Another thread may have been first; then its scale is looked at like any other.
            if l.len() == n { l.push(back.clone()); return Ok(back) }
        }
    }
    /// How many scales there are, and the last one: others may have put more there since.
    fn newest(&self, shelf: &dyn Shelf, first: &str, key: impl Fn(usize) -> String) -> Result<(usize, Option<Fit>), String> {
        let mut held = self.held.lock().map_err(|e| e.to_string())?;
        let l = held.entry(first.to_owned()).or_default();
        while l.len() < Self::MOST {
            let Some(f) = shelf.read(&key(l.len() + 1)).and_then(|t| serde_json::from_str(&t).ok()) else { break };
            l.push(f);
        }
        Ok((l.len(), l.last().cloned()))
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::sync::Arc;
    /// A folder in memory that two processes share.
    #[derive(Clone, Default)]
    pub struct Shared(pub Arc<Mutex<HashMap<String, String>>>);
    impl Shelf for Shared {
        fn key(&self, name: &str, _: &[f32], _: &[f32], nx: usize, ny: usize) -> String { format!("{name}.{nx}x{ny}") }
        fn read(&self, key: &str) -> Option<String> { self.0.lock().unwrap().get(key).cloned() }
        fn put(&self, key: &str, text: String) -> String { self.0.lock().unwrap().entry(key.to_owned()).or_insert(text).clone() }
    }
    fn make(v: &[f32]) -> Result<Fit, String> {
        let t = rustwx_fields::table()?;
        let (r, by) = rustwx_fields::auto::row(t, &rustwx_fields::auto::Unknown { name: "x", unit: "", long: "", change: false }, v)?;
        Ok(Fit::of(&r, "", by))
    }
    fn spot(nx: usize) -> Spot<'static> { Spot { name: "x", lat: &[], lon: &[], nx, ny: 1 } }
    fn ramp(a: f32, b: f32) -> Vec<f32> { (0..1000).map(|k| a + (b - a) * k as f32 / 999.0).collect() }
    #[test]
    fn two_processes_and_two_frames_have_one_scale() {
        let folder = Shared::default();
        let (one, two) = (Hold::on(Box::new(folder.clone())), Hold::on(Box::new(folder)));
        let a = one.fit(&spot(9), "", &ramp(14.0, 17.0), false, make).unwrap();
        // Fitted alone the second frame would have another scale.
        assert_ne!(a.levels, make(&ramp(14.6, 17.5)).unwrap().levels);
        assert_eq!(a, two.fit(&spot(9), "", &ramp(14.6, 17.5), false, make).unwrap());
        assert_eq!(a, one.fit(&spot(9), "", &ramp(14.6, 17.5), false, make).unwrap());
        // Another grid is another map.
        assert_ne!(a, two.fit(&spot(8), "", &ramp(1.0, 90.0), false, make).unwrap());
    }
    #[test]
    fn a_frame_with_nothing_sets_no_scale_and_what_outgrows_its_scale_gets_a_wider_one_for_good() {
        let h = Hold::on(Box::new(Shared::default()));
        let zero = vec![0.0; 1000];
        h.fit(&spot(9), "", &zero, true, make).unwrap();
        let a = h.fit(&spot(9), "", &ramp(0.0, 1.0), false, make).unwrap();
        assert!(a.levels.last().unwrap() < &2.0, "{a:?}");
        let b = h.fit(&spot(9), "", &ramp(0.0, 9.0), false, make).unwrap();
        assert!(b.serves(&ramp(0.0, 9.0)) && b != a);
        for v in [&ramp(0.0, 1.0), &zero] { assert_eq!(b, h.fit(&spot(9), "", v, v[999] == 0.0, make).unwrap()) }
        // Another unit than the one it was made for.
        assert_eq!(h.fit(&spot(9), "K", &ramp(0.0, 1.0), true, make).unwrap(), make(&ramp(0.0, 1.0)).unwrap());
    }
}
