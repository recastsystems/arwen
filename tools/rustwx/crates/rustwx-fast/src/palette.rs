//! Colour from value. The palette is a step table; a pixel that spans a range of values takes the palette's mean over
//! that range, which is what area sampling of the true colour edges would give.
use crate::canvas::Rgba;

#[derive(Clone, Debug)]
pub struct Palette {
    /// Edges, one more than `colors`.
    pub levels: Vec<f32>,
    pub colors: Vec<Rgba>,
    /// Values under this are not drawn.
    pub mask_below: Option<f32>,
    /// Colour below the first edge and from the last edge on.
    pub under: Option<Rgba>,
    pub over: Option<Rgba>,
    /// Whether the bar is drawn in equal bands with an edge label each (steps), or in proportion to value (ramp).
    pub steps: bool,
    edges: Vec<f32>,
    flat: Vec<[f32; 4]>,
    sums: Vec<[f64; 4]>,
    index: Vec<u16>,
    index_scale: f32,
}

impl Palette {
    pub fn new(levels: Vec<f32>, colors: Vec<Rgba>, mask_below: Option<f32>, under: Option<Rgba>, over: Option<Rgba>, steps: bool) -> Result<Self, String> {
        if levels.len() < 2 || colors.len() + 1 != levels.len() || levels.windows(2).any(|p| !(p[0] < p[1])) || levels.iter().any(|v| !v.is_finite()) {
            return Err("a palette needs increasing finite levels and one colour per interval".into());
        }
        let mut p = Self { levels, colors, mask_below, under, over, steps, edges: vec![], flat: vec![], sums: vec![], index: vec![], index_scale: 0.0 };
        p.prepare();
        Ok(p)
    }
    /// A ramp through `stops` (value, colour), cut in `n` even pieces between every two stops.
    pub fn ramp(stops: &[(f32, Rgba)], n: usize, mask_below: Option<f32>) -> Result<Self, String> {
        if stops.len() < 2 { return Err("a ramp needs two stops".into()) }
        let (mut levels, mut colors) = (vec![stops[0].0], vec![]);
        for s in stops.windows(2) {
            let ((a, c), (b, d)) = (s[0], s[1]);
            if a == b { continue }
            for k in 0..n {
                let t = (k as f32 + 0.5) / n as f32;
                let m = |x: f32, y: f32| x + (y - x) * t;
                colors.push(Rgba(m(c.0, d.0), m(c.1, d.1), m(c.2, d.2), m(c.3, d.3)));
                levels.push(a + (b - a) * (k + 1) as f32 / n as f32);
            }
        }
        let (u, o) = (colors.first().copied(), colors.last().copied());
        Self::new(levels, colors, mask_below, u, o, false)
    }
    fn prepare(&mut self) {
        // One table with the mask folded in: the interval -inf..edges[0] is flat[0], and so on up to +inf.
        let clear = Rgba(0.0, 0.0, 0.0, 0.0);
        let mut e = self.levels.clone();
        let mut c = vec![self.under.unwrap_or(clear)];
        c.extend(&self.colors);
        c.push(self.over.or(self.colors.last().copied()).unwrap_or(clear));
        if let Some(m) = self.mask_below {
            let k = e.partition_point(|v| *v <= m);
            c.drain(..k);
            e.drain(..k);
            e.insert(0, m);
            c.insert(0, clear);
        }
        self.flat = c.iter().map(|c| [c.0 * c.3, c.1 * c.3, c.2 * c.3, c.3]).collect();
        self.sums = vec![[0.0; 4]; e.len()];
        for k in 1..e.len() {
            for j in 0..4 { self.sums[k][j] = self.sums[k - 1][j] + f64::from(self.flat[k][j]) * f64::from(e[k] - e[k - 1]) }
        }
        let n = 4096usize;
        let span = (e[e.len() - 1] - e[0]).max(f32::MIN_POSITIVE);
        self.index_scale = n as f32 / span;
        self.index = (0..=n + 1).map(|k| e.partition_point(|v| *v <= e[0] + span * k as f32 / n as f32) as u16).collect();
        self.edges = e;
    }
    /// The interval `v` lies in: 0 is below every edge.
    #[inline(always)]
    fn find(&self, v: f32) -> usize {
        let e = &self.edges;
        if v < e[0] { return 0 }
        if v >= e[e.len() - 1] { return e.len() }
        let mut k = self.index[((v - e[0]) * self.index_scale) as usize] as usize;
        while k > 0 && e[k - 1] > v { k -= 1 }
        while e[k] <= v { k += 1 }
        k
    }
    /// The first value that is drawn at all, when everything below it is clear.
    pub fn floor(&self) -> f32 { if self.flat[0][3] == 0.0 { self.edges[0] } else { f32::NEG_INFINITY } }

    /// Premultiplied colour of one value.
    #[inline(always)]
    pub fn at(&self, v: f32) -> [f32; 4] { self.flat[self.find(v)] }

    #[inline(always)]
    fn integral(&self, v: f32, k: usize) -> [f64; 4] {
        // From edges[0]; intervals 0 and last reach beyond the table, with their flat colour.
        let base = if k == 0 { 0 } else { k - 1 };
        let d = f64::from(v - self.edges[base]);
        let (s, c) = (&self.sums[base], &self.flat[k]);
        [s[0] + d * f64::from(c[0]), s[1] + d * f64::from(c[1]), s[2] + d * f64::from(c[2]), s[3] + d * f64::from(c[3])]
    }
    /// Premultiplied mean colour of the values `v - span/2 .. v + span/2`.
    #[inline(always)]
    pub fn mean(&self, v: f32, span: f32) -> [f32; 4] {
        let (a, b) = (v - span * 0.5, v + span * 0.5);
        let (i, j) = (self.find(a), self.find(b));
        if i == j { return self.flat[i] }
        let (p, q) = (self.integral(a, i), self.integral(b, j));
        let d = 1.0 / f64::from(b - a);
        [((q[0] - p[0]) * d) as f32, ((q[1] - p[1]) * d) as f32, ((q[2] - p[2]) * d) as f32, ((q[3] - p[3]) * d) as f32]
    }
    /// Where `v` stands on the bar, 0 to 1.
    pub fn place(&self, v: f32) -> f32 {
        let l = &self.levels;
        let n = l.len() - 1;
        if self.steps {
            let k = l.partition_point(|e| *e <= v).clamp(1, n) - 1;
            ((k as f32 + (v - l[k]) / (l[k + 1] - l[k])) / n as f32).clamp(0.0, 1.0)
        } else {
            ((v - l[0]) / (l[n] - l[0])).clamp(0.0, 1.0)
        }
    }
    /// The bar's colour at place `t`.
    pub fn bar(&self, t: f32) -> Rgba {
        let n = self.colors.len();
        if self.steps { return self.colors[((t * n as f32) as usize).min(n - 1)] }
        let v = self.levels[0] + (self.levels[n] - self.levels[0]) * t;
        self.colors[self.levels.partition_point(|e| *e <= v).clamp(1, n) - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p() -> Palette {
        Palette::new(vec![10.0, 20.0, 40.0], vec![Rgba(100.0, 0.0, 0.0, 1.0), Rgba(0.0, 200.0, 0.0, 1.0)], Some(10.0), None, None, true).unwrap()
    }
    #[test]
    fn a_pixel_inside_one_band_has_its_colour() {
        assert_eq!(p().mean(15.0, 2.0), [100.0, 0.0, 0.0, 1.0]);
        assert_eq!(p().at(9.99), [0.0; 4]);
        assert_eq!(p().at(10.0), [100.0, 0.0, 0.0, 1.0]);
        assert_eq!(p().at(500.0), [0.0, 200.0, 0.0, 1.0]);
    }
    #[test]
    fn a_pixel_across_an_edge_is_mixed_by_area() {
        let c = p().mean(20.0, 4.0);
        assert!((c[0] - 50.0).abs() < 1e-3 && (c[1] - 100.0).abs() < 1e-3);
        assert!((p().mean(10.0, 4.0)[3] - 0.5).abs() < 1e-6);
    }
}
