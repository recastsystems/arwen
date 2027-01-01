//! Bound the GPU working set of the postprocessor. Arrays are layered
//! [field][level][cell] so a column pass can keep all levels of a strip.
//! Horizontal stencils must instead batch complete planes.
use std::borrow::Cow;
use std::ops::Range;

use crate::gpu::GpuPost;
use crate::state::{ColumnState, MassState, Shape, StateInputs, check_inputs};
use crate::surface::{SurfaceField, SurfaceInputs, SurfaceOptions};

/// Payload budget. The driver, modules, local memory and allocation rounding
/// need additional space. No concurrent groups share a frame's GPU.
pub const BYTES: usize = 256 << 20;

#[derive(Clone, Copy)]
pub struct Tile {
    start: usize,
    pub cells: usize,
    total: usize,
}

impl Tile {
    /// Split independent columns and retain a final short strip. Count
    /// inputs, outputs and scratch in four-byte words per column.
    pub fn columns(total: usize, words: usize) -> impl Iterator<Item = Self> {
        Self::rows(1, total, words, BYTES)
    }

    pub(crate) fn rows(nx: usize, ny: usize, words: usize, bytes: usize) -> impl Iterator<Item = Self> {
        let rows = (bytes / 4 / words / nx).max(1);
        (0..ny).step_by(rows).map(move |y| Self { start: y * nx, cells: (ny - y).min(rows) * nx, total: nx * ny })
    }

    pub fn range(self) -> Range<usize> {
        self.start..self.start + self.cells
    }

    /// Take the same columns from every input plane. No copies for one
    /// plane or when the full volume fits.
    pub fn pack<T: Copy>(self, planes: &[T]) -> Cow<'_, [T]> {
        assert_eq!(planes.len() % self.total, 0);
        if self.cells == self.total {
            return Cow::Borrowed(planes);
        }
        if planes.len() == self.total {
            return Cow::Borrowed(&planes[self.range()]);
        }
        let mut dst = Vec::with_capacity(planes.len() / self.total * self.cells);
        for plane in planes.chunks_exact(self.total) {
            dst.extend_from_slice(&plane[self.range()]);
        }
        Cow::Owned(dst)
    }

    /// As in pack, but form a single kernel argument from disjoint field
    /// slices without first assembling a second full-resolution volume.
    pub fn pack_many<'a>(self, fields: &[&'a [f32]]) -> Cow<'a, [f32]> {
        if let [single] = fields {
            return self.pack(*single);
        }
        let words: usize = fields.iter().map(|x| x.len() / self.total).sum();
        let mut dst = Vec::with_capacity(words * self.cells);
        for field in fields {
            assert_eq!(field.len() % self.total, 0);
            for plane in field.chunks_exact(self.total) {
                dst.extend_from_slice(&plane[self.range()]);
            }
        }
        Cow::Owned(dst)
    }

    pub fn store<T: Copy>(self, packed: &[T], planes: &mut [T]) {
        assert_eq!(planes.len() % self.total, 0);
        assert_eq!(packed.len(), planes.len() / self.total * self.cells);
        for (dst, src) in planes.chunks_exact_mut(self.total).zip(packed.chunks_exact(self.cells)) {
            dst[self.range()].copy_from_slice(src);
        }
    }

    /// Assemble a frame from independent column passes, returning a single
    /// pass directly on small grids.
    pub fn map<E>(n: usize, words: usize, mut run: impl FnMut(Self) -> Result<Vec<f32>, E>) -> Result<Vec<f32>, E> {
        let mut out = Vec::new();
        for tile in Self::columns(n, words) {
            let planes = run(tile)?;
            if tile.cells == n {
                return Ok(planes);
            }
            if tile.start == 0 {
                out.resize(planes.len() / tile.cells * n, 0.);
            }
            tile.store(&planes, &mut out);
        }
        Ok(out)
    }

    // State builds destagger winds. Extra U faces occur in *every* row,
    // and adjacent strips read the same V face at their shared boundary.
    fn inputs(self, src: &StateInputs) -> StateInputs {
        let Shape { nx, ny, nz } = src.shape;
        let rows = self.cells / nx;
        let u = Tile { start: self.start / nx * (nx + 1), cells: rows * (nx + 1), total: ny * (nx + 1) };
        let v = Tile { cells: self.cells + nx, total: self.total + nx, ..self };
        StateInputs {
            shape: Shape { nx, ny: rows, nz },
            mass: self.pack(&src.mass).into_owned(),
            present: src.present,
            ph: self.pack(&src.ph).into_owned(),
            phb: self.pack(&src.phb).into_owned(),
            u_stag: u.pack(&src.u_stag).into_owned(),
            v_stag: v.pack(&src.v_stag).into_owned(),
            mu: src.mu[self.range()].to_vec(),
            mub: src.mub[self.range()].to_vec(),
            c3f: src.c3f.clone(),
            c4f: src.c4f.clone(),
            p_top: src.p_top,
        }
    }
}

pub(crate) fn group_a(
    gpu: &GpuPost,
    inp: &StateInputs,
    sf: &SurfaceInputs,
    opt: &SurfaceOptions,
) -> Result<(ColumnState, Vec<f32>), String> {
    check_inputs(inp)?;
    let shape = inp.shape;
    let n = shape.ncell();
    if shape.nx == 0 || n == 0 || sf.ncell != n {
        return Err("state and surface require matching nonempty grids".into());
    }
    let run = |i: &StateInputs, s: &SurfaceInputs| -> Result<_, String> {
        let dstate = gpu.build_state(i).map_err(|e| e.to_string())?;
        let surface = gpu.surface(s, opt, Some(&dstate)).map_err(|e| e.to_string())?;
        let state = gpu.download_state(&dstate).map_err(|e| e.to_string())?;
        Ok((state, surface))
    };
    // At most 30 mass-level volumes with both staggered faces and state,
    // plus coefficients, interface top and surface fields.
    let words = 32 * shape.nz + 64;
    if n * words <= BYTES / 4 {
        return run(inp, sf);
    }
    let mut state = ColumnState {
        shape,
        mass: vec![0.; MassState::COUNT * shape.mass_volume()],
        interface: vec![0.; 2 * shape.interface_volume()],
    };
    let mut surface = vec![0.; SurfaceField::COUNT * n];
    for t in Tile::rows(shape.nx, shape.ny, words, BYTES) {
        let s = SurfaceInputs { ncell: t.cells, planes: t.pack(&sf.planes).into_owned(), present: sf.present };
        let (st, planes) = run(&t.inputs(inp), &s)?;
        t.store(&st.mass, &mut state.mass);
        t.store(&st.interface, &mut state.interface);
        t.store(&planes, &mut surface);
    }
    Ok((state, surface))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_pass_preserves_noncontiguous_input_slots() {
        let n = 23;
        let input: Vec<f32> = (0..n * 5).map(|i| i as f32).collect();
        let parts = [&input[n * 3..], &input[..n], &input[n * 2..n * 3]];
        for words in [1, BYTES / 4 / 5] {
            let output = Tile::map(n, words, |t| Ok::<_, ()>(t.pack_many(&parts).into_owned())).unwrap();
            assert_eq!(output, parts.concat());
        }
    }

    #[test]
    fn uneven_strips_keep_the_staggered_faces_and_plane_order() {
        let shape = Shape { nx: 3, ny: 5, nz: 2 };
        let seq = |n| (0..n).map(|i| i as f32).collect::<Vec<_>>();
        let s = StateInputs {
            shape,
            mass: seq(60),
            present: 0,
            ph: seq(45),
            phb: seq(45),
            u_stag: seq(40),
            v_stag: seq(36),
            mu: seq(15),
            mub: seq(15),
            c3f: seq(3),
            c4f: seq(3),
            p_top: 0.,
        };
        let mut out = vec![0.; 60];
        let mut counts = Vec::new();
        for t in Tile::rows(3, 5, 1, 24) {
            let x = t.inputs(&s);
            counts.push(x.shape.ny);
            t.store(&x.mass, &mut out);
            let split = t.pack_many(&[&s.mass[..30], &s.mass[30..]]);
            assert_eq!(split.as_ref(), x.mass.as_slice());
            for k in 0..2 {
                let y = t.start / 3;
                let rows = x.shape.ny;
                assert_eq!(x.u_stag[k * 4 * rows..(k + 1) * 4 * rows], s.u_stag[k * 20 + y * 4..k * 20 + (y + rows) * 4]);
                assert_eq!(
                    x.v_stag[k * 3 * (rows + 1)..(k + 1) * 3 * (rows + 1)],
                    s.v_stag[k * 18 + y * 3..k * 18 + (y + rows + 1) * 3]
                );
            }
        }
        assert_eq!(counts, vec![2, 2, 1]);
        assert_eq!(out, s.mass);
    }
}
