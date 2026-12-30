//! `--leave-out-unavailable`: one launch that leaves out the named products its frames cannot draw.
//!
//! A named product the frames cannot draw fails a launch, so the render door listed the products first and launched a
//! second time with those that could be drawn: two launches, each opening and hashing the frames, for one request.
//! The rows are the listing's own (`list_products`), so the verdict is the same one.

use super::sfire::CatalogRow;

/// `(the products to draw, those left out as (slug, detail, code))` of `requested`, in the order asked.
///
/// A product without a row stays: a group keyword, a section, a slug only the renderer can answer. A `var:` term is
/// left out where no frame holds the plane (`stored`). A frame whose active fire is invalid stays, so that its refusal
/// is an error and not a skip.
pub(super) fn verdict(
    rows: &[CatalogRow],
    requested: &[&str],
    stored: impl Fn(&str) -> bool,
) -> (Vec<String>, Vec<(String, String, String)>) {
    let (mut draw, mut out) = (Vec::<String>::new(), Vec::<(String, String, String)>::new());
    for &term in requested {
        if term.is_empty() || draw.iter().any(|seen| seen == term) || out.iter().any(|seen| seen.0 == term) {
            continue;
        }
        // The last row of a slug counts, as in a table keyed by slug.
        match rows.iter().rev().find(|row| row.0 == term) {
            Some((_, _, status, detail, code)) if *status != "renderable" && *code != "invalid-active-fire-domain" => {
                out.push((term.to_string(), detail.clone(), code.to_string()));
            }
            None if term.strip_prefix("var:").is_some_and(|name| !stored(name)) => out.push((
                term.to_string(),
                format!(
                    "no stored 2-D variable '{}' in this store; gpuwm render --list-products names the ones there are",
                    &term["var:".len()..]
                ),
                "not-stored".to_string(),
            )),
            _ => draw.push(term.to_string()),
        }
    }
    (draw, out)
}

/// The line a caller reads: tab-separated, as a listing's `PRODUCT` rows are.
pub(super) fn say(left_out: &[(String, String, String)]) {
    for (slug, detail, code) in left_out {
        println!("UNAVAILABLE\t{slug}\t{detail}\t{code}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_listing_refuses_is_left_out_and_the_rest_keeps_its_order() {
        let row = |slug: &str, kind, status, code| (slug.to_string(), kind, status, format!("why {slug}"), code);
        let rows = vec![
            row("2m_temperature", "direct", "renderable", "renderable"),
            row("10m_wind_gusts", "direct", "missing-fields", "missing-fields"),
            row("qpf_6h", "windowed", "blocked", "windowed-blocked"),
            row("fire_area", "fire", "excluded", "invalid-active-fire-domain"),
        ];
        let asked = ["qpf_6h", "fire_area", "all", "2m_temperature", "10m_wind_gusts", "var:x", "2m_temperature"];
        let (draw, out) = verdict(&rows, &asked, |_| true);
        assert_eq!(draw, ["fire_area", "all", "2m_temperature", "var:x"]);
        assert_eq!(out.iter().map(|row| row.0.as_str()).collect::<Vec<_>>(), ["qpf_6h", "10m_wind_gusts"]);
        let (draw, out) = verdict(&rows, &["var:x", "var:y"], |name| name == "y");
        assert_eq!((draw, out[0].2.as_str()), (vec!["var:y".to_string()], "not-stored"));
    }
}
