//! A prepared list of card commands, handed to the driver in one call.
//!
//! A domain in tiles sends each window's fields in groups: wait for an event, start a batch of copies, record an
//! event, up to seventeen times a direction.  One by one from Python each of these takes the interpreter's lock and
//! gives it back.  Here the caller keeps the list as a table of [`Row`]s and this loop issues it, in order.  Nothing
//! is waited for, no field data is read, and nothing calls back.

type Wait = unsafe extern "system" fn(u64, u64, u32) -> i32;
type Record = unsafe extern "system" fn(u64, u64) -> i32;
type Copies = unsafe extern "system" fn(usize, u64, u64, u64) -> i32;

/// The driver's own entries: cuStreamWaitEvent, cuEventRecord, cuMemcpy3DBatchAsync_v2.
#[repr(C)]
pub struct Driver {
    pub wait: Option<Wait>,
    pub record: Option<Record>,
    pub copies: Option<Copies>,
}

/// `kind` 1: `stream` waits for the event `what`.  2: the event `what` is recorded on `stream`.
/// 3: the `count` copy descriptors at the address `what` start on `stream`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Row {
    pub kind: u32,
    pub count: u32,
    pub stream: u64,
    pub what: u64,
}

/// Issue `rows` in order; the first refusal ends it.  `issued` receives how many rows the driver took.
///
/// Returns 0, the driver's own positive code, or a negative code for a table that is refused before its first row.
///
/// # Safety
/// `driver` holds entries of the driver that made every stream and event named; `rows` names `count` rows.  The
/// descriptors, the memory they name, the streams and the events stay alive as the driver asks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_card_rows_issue(driver: *const Driver, rows: *const Row, count: usize,
    issued: *mut usize) -> i32 {
    if driver.is_null() || issued.is_null() || (rows.is_null() && count != 0) {
        return -1;
    }
    unsafe { *issued = 0 };
    let Driver { wait: Some(wait), record: Some(record), copies: Some(copies) } = (unsafe { &*driver }) else {
        return -2;
    };
    let rows = if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(rows, count) } };
    if rows.iter().any(|r| !(1..=3).contains(&r.kind) || r.stream == 0 || r.what == 0 || (r.kind == 3 && r.count == 0)) {
        return -3;
    }
    for (at, row) in rows.iter().enumerate() {
        let code = unsafe {
            match row.kind {
                1 => wait(row.stream, row.what, 0),
                2 => record(row.what, row.stream),
                _ => copies(row.count as usize, row.what, 0, row.stream),
            }
        };
        if code != 0 {
            return code;
        }
        unsafe { *issued = at + 1 };
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! { static SEEN: RefCell<Vec<(u32, u64, u64, usize)>> = const { RefCell::new(Vec::new()) }; }
    fn note(row: (u32, u64, u64, usize)) -> i32 {
        SEEN.with_borrow_mut(|seen| seen.push(row));
        if row.2 == 666 { 400 } else { 0 }
    }
    unsafe extern "system" fn wait(stream: u64, event: u64, flags: u32) -> i32 { note((1, stream, event, flags as usize)) }
    unsafe extern "system" fn record(event: u64, stream: u64) -> i32 { note((2, stream, event, 0)) }
    unsafe extern "system" fn copies(n: usize, ops: u64, flags: u64, stream: u64) -> i32 {
        assert_eq!(flags, 0);
        note((3, stream, ops, n))
    }
    const DRIVER: Driver = Driver { wait: Some(wait), record: Some(record), copies: Some(copies) };
    const fn row(kind: u32, count: u32, stream: u64, what: u64) -> Row { Row { kind, count, stream, what } }
    fn issue(rows: &[Row]) -> (i32, usize, Vec<(u32, u64, u64, usize)>) {
        SEEN.with_borrow_mut(Vec::clear);
        let mut issued = 99;
        let code = unsafe { gpuwm_card_rows_issue(&DRIVER, rows.as_ptr(), rows.len(), &mut issued) };
        (code, issued, SEEN.with_borrow(Clone::clone))
    }

    #[test]
    fn rows_reach_the_driver_in_their_order_and_with_their_own_words() {
        assert_eq!(std::mem::size_of::<Row>(), 24);
        assert_eq!(issue(&[row(1, 0, 7, 11), row(3, 5, 7, 4096), row(2, 0, 7, 12)]),
            (0, 3, vec![(1, 7, 11, 0), (3, 7, 4096, 5), (2, 7, 12, 0)]));
        assert_eq!(issue(&[]), (0, 0, vec![]));
    }

    #[test]
    fn the_first_refusal_of_the_driver_ends_the_list_and_says_where() {
        let (code, issued, seen) = issue(&[row(1, 0, 7, 11), row(3, 5, 7, 666), row(2, 0, 7, 12)]);
        assert_eq!((code, issued, seen.len()), (400, 1, 2));
    }

    #[test]
    fn a_bad_row_is_refused_before_anything_is_issued() {
        for bad in [row(0, 0, 7, 1), row(4, 0, 7, 1), row(1, 0, 0, 1), row(2, 0, 7, 0), row(3, 0, 7, 1)] {
            assert_eq!(issue(&[row(1, 0, 7, 11), bad]), (-3, 0, vec![]));
        }
        let mut issued = 9;
        let none = Driver { copies: None, ..DRIVER };
        assert_eq!(unsafe { gpuwm_card_rows_issue(&none, std::ptr::null(), 0, &mut issued) }, -2);
        assert_eq!(unsafe { gpuwm_card_rows_issue(&DRIVER, std::ptr::null(), 1, &mut issued) }, -1);
    }
}
