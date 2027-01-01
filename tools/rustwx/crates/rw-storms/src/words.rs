//! Where a place is, in words: the nearest town of the renderer's own table, with its state or country.
use std::sync::OnceLock;

/// Farther from the nearest town than this, nobody is helped by its name.
const FAR_KM: f64 = 150.0;
/// So near, the town itself is the place.
const NEAR_KM: f64 = 3.0;

struct Town { lat: f64, lon: f64, people: u32, name: String, land: &'static str }

fn towns() -> &'static [Town] {
    static TOWNS: OnceLock<Vec<Town>> = OnceLock::new();
    TOWNS.get_or_init(|| {
        let lands = include_str!("../data/lands.txt");
        let named = |code: &str| lands.lines().filter_map(|l| l.strip_prefix("land\t")?.split_once('\t')).find(|l| l.0 == code).map_or("", |l| l.1);
        let mut states = lands.lines().filter_map(|l| l.strip_prefix("state\t"));
        include_str!("../../rustwx-products/data/world-places.txt").lines().filter(|l| !l.starts_with('#')).filter_map(|l| {
            let p: Vec<&str> = l.split('\t').collect();
            let land = if *p.first()? == "USA" { states.next()? } else { named(p[0]) };
            let name = p.get(4)?.split_whitespace().collect::<Vec<_>>().join(" ").replace("Ft. ", "Fort ");
            Some(Town { lat: p[1].parse().ok()?, lon: p[2].parse().ok()?, people: p[3].parse().unwrap_or(0), name, land })
        }).collect()
    })
}

/// Every town: name, latitude, longitude and people, most people first.
pub fn all() -> impl Iterator<Item = (&'static str, f64, f64, u32)> { towns().iter().map(|t| (t.name.as_str(), t.lat, t.lon, t.people)) }

/// Kilometres between two places, and the bearing of the second from the first in degrees.
pub fn way(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, q, d) = (a.0.to_radians(), b.0.to_radians(), (b.1 - a.1).to_radians());
    let h = ((q - p) * 0.5).sin().powi(2) + p.cos() * q.cos() * (d * 0.5).sin().powi(2);
    let east = d.sin() * q.cos();
    let north = p.cos() * q.sin() - p.sin() * q.cos() * d.cos();
    (2.0 * 6371.0 * h.sqrt().min(1.0).asin(), east.atan2(north).to_degrees().rem_euclid(360.0))
}

/// `14 km NW of Gainesville, Florida`; nothing where no town is near.
pub fn place(lat: f64, lon: f64) -> Option<String> {
    const WINDS: [&str; 16] = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
    let (t, (km, turn)) = towns().iter().filter(|t| (t.lat - lat).abs() < FAR_KM / 110.0).map(|t| (t, way((t.lat, t.lon), (lat, lon)))).min_by(|a, b| a.1.0.total_cmp(&b.1.0))?;
    if km > FAR_KM { return None }
    let town = if t.land.is_empty() || t.land == t.name { t.name.clone() } else { format!("{}, {}", t.name, t.land) };
    Some(if km < NEAR_KM { format!("at {town}") } else { format!("{km:.0} km {} of {town}", WINDS[(turn / 22.5).round() as usize % 16]) })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_place_is_named_after_the_nearest_town() {
        assert_eq!(place(29.651, -82.325).as_deref(), Some("at Gainesville, Florida"));
        assert_eq!(place(29.741, -82.428).as_deref(), Some("14 km NW of Gainesville, Florida"));
        assert_eq!(place(33.2, -97.5).as_deref(), Some("35 km W of Denton, Texas"));
        assert_eq!(place(45.44, 9.7).as_deref().map(|w| w.ends_with(", Italy")), Some(true));
        assert_eq!(place(41.02, -94.80).as_deref(), Some("93 km ESE of Council Bluffs, Iowa"));
        assert_eq!(place(-31.0, 100.0), None);
    }
    #[test]
    fn every_town_has_its_land() {
        let bare: Vec<&str> = towns().iter().filter(|t| t.land.is_empty()).map(|t| t.name.as_str()).collect();
        assert!(towns().len() > 7000 && bare.is_empty(), "{} {bare:?}", towns().len());
    }
}
