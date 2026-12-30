//! `target[...] = source` for two arrays in memory of one type and shape, whatever their steps, on several threads.

/// Copy `shape` cells of `width` bytes. `from_steps` and `to_steps` are the bytes from one cell to the next along each axis.
///
/// # Safety
/// Both arrays hold every cell their steps reach, and no cell of `to` is one of `from` or lies in it twice.
pub unsafe fn lay(from: *const u8, from_steps: &[i64], to: *mut u8, to_steps: &[i64], shape: &[usize], width: usize) {
    if shape.contains(&0) { return; }
    // Axes of one cell are left out, and neighbours that run on in both arrays are one axis.
    let mut axes: Vec<(usize, i64, i64)> = Vec::new();
    for ((&n, &a), &b) in shape.iter().zip(from_steps).zip(to_steps) {
        if n == 1 { continue; }
        match axes.last_mut() {
            Some(last) if last.1 == a * n as i64 && last.2 == b * n as i64 => *last = (last.0 * n, a, b),
            _ => axes.push((n, a, b)),
        }
    }
    let cells: usize = axes.iter().map(|axis| axis.0).product();
    let threads = (cells * width >> 20).min(8).min(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    let (from, to) = (from as usize, to as usize);
    let Some(&(first, a, b)) = axes.first() else { return unsafe { row(from, to, 1, 0, 0, width) } };
    std::thread::scope(|scope| {
        for part in 0..threads.min(first) {
            let share = threads.min(first);
            let (start, stop) = (first * part / share, first * (part + 1) / share);
            let rest = &axes[1..];
            let work = move || unsafe {
                nest(from.wrapping_add_signed(start as isize * a as isize), to.wrapping_add_signed(start as isize * b as isize), (stop - start, a, b), rest, width)
            };
            if part + 1 == share { work() } else { scope.spawn(work); }
        }
    });
}

unsafe fn nest(from: usize, to: usize, (n, a, b): (usize, i64, i64), rest: &[(usize, i64, i64)], width: usize) {
    let Some((&next, further)) = rest.split_first() else { return unsafe { row(from, to, n, a, b, width) } };
    for at in 0..n as isize {
        unsafe { nest(from.wrapping_add_signed(at * a as isize), to.wrapping_add_signed(at * b as isize), next, further, width) };
    }
}

unsafe fn row(from: usize, to: usize, n: usize, a: i64, b: i64, width: usize) {
    if n == 1 || a == width as i64 && b == width as i64 {
        return unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n * width) };
    }
    macro_rules! cells { ($t:ty) => { for at in 0..n as isize {
        let value = unsafe { (from.wrapping_add_signed(at * a as isize) as *const $t).read_unaligned() };
        unsafe { (to.wrapping_add_signed(at * b as isize) as *mut $t).write_unaligned(value) };
    } } }
    match width {
        1 => cells!(u8),
        2 => cells!(u16),
        4 => cells!(u32),
        8 => cells!(u64),
        _ => for at in 0..n as isize {
            unsafe { std::ptr::copy_nonoverlapping(from.wrapping_add_signed(at * a as isize) as *const u8, to.wrapping_add_signed(at * b as isize) as *mut u8, width) };
        },
    }
}
