//! Fields made once and shared: who asks for a field while another thread makes it waits for that one, and no order of
//! asking, on however few or many threads, can leave them waiting for each other.
//!
//! A thread of a rayon pool that waits for the rest of its own loop takes up other work meanwhile. Were a field made
//! by such loops on the asker's pool, that other work might be a product that asks for the very field the loop belongs
//! to, or for one whose maker waits for this thread's; neither would ever end. Three rules rule that out:
//! 1. a field is made on the makers' threads, a pool of its own ([`on_makers`]);
//! 2. the asker stands still until it is there, and takes up nothing else;
//! 3. a maker asks for no shared field: what it starts from is fetched before, by the asker (`inputs`).
//!
//! So a maker's loops need makers' threads alone, those never wait, and every wait ends.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use crate::error::{WrfError, WrfResult};

/// A field several products read: the vector it was computed into, shared, never copied.
pub type SharedField = Arc<Vec<f64>>;

/// A place among the kept fields: the field, or the maker everybody else waits for.
enum Slot {
    Ready(SharedField),
    Making(Arc<Making>),
}

/// One field being made: `None` until its maker is done, then the field, or `Some(None)` where the maker failed.
#[derive(Default)]
struct Making {
    done: Mutex<Option<Option<SharedField>>>,
    bell: Condvar,
}

impl Making {
    fn finish(&self, field: Option<SharedField>) {
        *held(&self.done) = Some(field);
        self.bell.notify_all();
    }

    /// Stand still until the maker is done; `None` where it failed.
    fn wait(&self) -> Option<SharedField> {
        let mut done = held(&self.done);
        loop {
            if let Some(field) = &*done {
                return field.clone();
            }
            done = self.bell.wait(done).unwrap_or_else(|poison| poison.into_inner());
        }
    }
}

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|poison| poison.into_inner())
}

thread_local! {
    /// Whether this thread is one of the makers'.
    static MAKER: Cell<bool> = const { Cell::new(false) };
}

/// Run `work`, and every loop in it, on the makers' threads, as many as the first asker's pool has, and stand still
/// until it is done.
pub(crate) fn on_makers<T: Send>(work: impl FnOnce() -> T + Send) -> WrfResult<T> {
    static MAKERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    if MAKER.with(Cell::get) {
        return Ok(work());
    }
    let short = || WrfError::Compute("no threads could be started to make a shared field".into());
    let threads = rayon::current_num_threads();
    let makers = MAKERS
        .get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|k| format!("maker-{k}"))
                // Loops taken up within loops lie on one stack, deeper the busier the machine; std's 2 MiB was once too little.
                .stack_size(32 << 20)
                .start_handler(|_| MAKER.with(|maker| maker.set(true)))
                .build()
                .ok()
        })
        .as_ref()
        .ok_or_else(short)?;
    if rayon::current_thread_index().is_none() {
        return Ok(makers.install(work));
    }
    // A pool's own thread that installs work in another pool takes up other work of its own until that is done, so a
    // plain thread stands between.
    std::thread::scope(|scope| {
        let asked = std::thread::Builder::new().spawn_scoped(scope, || makers.install(work)).map_err(|_| short())?;
        asked.join().map_or_else(|panic| std::panic::resume_unwind(panic), Ok)
    })
}

/// The fields kept, by key.
#[derive(Default)]
pub(crate) struct SharedFields {
    slots: Mutex<HashMap<String, Slot>>,
    /// The key of every field made here, in order.
    #[cfg(test)]
    pub(crate) made: Mutex<Vec<String>>,
}

impl SharedFields {
    pub(crate) fn clear(&self) {
        held(&self.slots).clear();
    }

    /// The field `key` where it is there already.
    pub(crate) fn get(&self, key: &str) -> Option<SharedField> {
        match held(&self.slots).get(key) {
            Some(Slot::Ready(field)) => Some(Arc::clone(field)),
            _ => None,
        }
    }

    /// Keep `field` as `key`, or return the one already kept.
    pub(crate) fn put(&self, key: String, field: Vec<f64>) -> SharedField {
        let mut slots = held(&self.slots);
        if let Some(Slot::Ready(kept)) = slots.get(&key) {
            return Arc::clone(kept);
        }
        #[cfg(test)]
        held(&self.made).push(key.clone());
        let field = Arc::new(field);
        slots.insert(key, Slot::Ready(Arc::clone(&field)));
        field
    }

    /// The field `key`, made once while it is kept.
    ///
    /// `inputs` fetches the shared fields `make` starts from, on the thread that asks, before the place is taken; `make`
    /// works on the makers' threads and asks for none. So a chain (height above ground from height from geopotential)
    /// is waited for link by link.
    pub(crate) fn get_or_make<I: Send>(
        &self,
        key: &str,
        inputs: impl FnOnce() -> WrfResult<I>,
        make: impl FnOnce(I) -> WrfResult<Vec<f64>> + Send,
    ) -> WrfResult<SharedField> {
        let begun = match held(&self.slots).get(key) {
            Some(Slot::Ready(field)) => {
                drop(crate::timings::span("uses", key));
                return Ok(Arc::clone(field));
            }
            Some(Slot::Making(making)) => Some(Arc::clone(making)),
            None => None,
        };
        assert!(!MAKER.with(Cell::get), "{key} is asked for by the maker of another field, which must fetch it in its inputs");
        if let Some(making) = begun {
            let _timed = crate::timings::span("wait", key);
            if let Some(field) = making.wait() {
                return Ok(field);
            }
        }
        let inputs = inputs()?;
        let making = loop {
            let mut slots = held(&self.slots);
            match slots.get(key) {
                Some(Slot::Ready(field)) => return Ok(Arc::clone(field)),
                Some(Slot::Making(making)) => {
                    let making = Arc::clone(making);
                    drop(slots);
                    let _timed = crate::timings::span("wait", key);
                    // Where that maker fails, the next to ask takes the place and reports an error of its own.
                    if let Some(field) = making.wait() {
                        return Ok(field);
                    }
                }
                None => {
                    let making = Arc::new(Making::default());
                    slots.insert(key.to_string(), Slot::Making(Arc::clone(&making)));
                    break making;
                }
            }
        };
        let _timed = crate::timings::span("held", key);
        let mut turn = Turn { fields: self, key, making: Some(making) };
        #[cfg(test)]
        held(&self.made).push(key.to_string());
        let field = Arc::new(on_makers(move || make(inputs))??);
        turn.end(Some(Arc::clone(&field)));
        Ok(field)
    }
}

/// The place a maker has taken; dropped without a field (the maker failed or panicked) it is free again.
struct Turn<'a> {
    fields: &'a SharedFields,
    key: &'a str,
    making: Option<Arc<Making>>,
}

impl Turn<'_> {
    /// Fill the place, or empty it, and wake who waits. Where the fields were cleared meanwhile, what was let go stays
    /// gone.
    fn end(&mut self, field: Option<SharedField>) {
        let Some(making) = self.making.take() else { return };
        let mut slots = held(&self.fields.slots);
        if matches!(slots.get(self.key), Some(Slot::Making(held)) if Arc::ptr_eq(held, &making)) {
            match &field {
                Some(field) => slots.insert(self.key.to_string(), Slot::Ready(Arc::clone(field))),
                None => slots.remove(self.key),
            };
        }
        drop(slots);
        making.finish(field);
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.end(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// Runs `work` in a pool of `threads`, and fails if it does not come back.
    fn comes_back(threads: usize, work: impl Fn() + Send + Sync + 'static) {
        let (said, heard) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(work);
            let _ = said.send(());
        });
        heard.recv_timeout(std::time::Duration::from_secs(600)).unwrap_or_else(|_| panic!("stands still on {threads} threads"));
    }

    fn loops(cells: usize, value: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
        (0..cells).into_par_iter().with_max_len(7).map(|i| (0..40).fold(value(i), |x, _| (x + 1.0e-9).sqrt() * x.sqrt())).collect()
    }

    /// A chain of eight fields and many products that ask for them in every order, inside loops of their own.
    fn a_frame() {
        fn field(fields: &SharedFields, k: usize) -> SharedField {
            let inputs = || if k == 0 { Ok(None) } else { Ok(Some((field(fields, k - 1), field(fields, k / 2)))) };
            fields
                .get_or_make(&k.to_string(), inputs, |below| {
                    Ok(match below {
                        None => loops(500, |i| i as f64),
                        Some((a, b)) => loops(500, |i| a[i] + b[i]),
                    })
                })
                .unwrap()
        }
        let fields = SharedFields::default();
        (0..64usize).into_par_iter().with_max_len(1).for_each(|product| {
            let (one, other) = rayon::join(|| field(&fields, product * 5 % 8), || field(&fields, product * 3 % 8));
            assert_eq!(loops(100, |i| one[i] + other[i]).len(), 100);
        });
        let mut made = held(&fields.made).clone();
        made.sort();
        assert_eq!(made, (0..8).map(|k| k.to_string()).collect::<Vec<_>>(), "each field is made once");
    }

    #[test]
    fn products_that_share_fields_come_back_on_any_number_of_threads() {
        for threads in [1, 2, 3, 10, 40] {
            comes_back(threads, || (0..60).for_each(|_| a_frame()));
        }
    }

    /// The case that stood still: the maker's own thread takes up, in the middle of its loop, a product that asks for the
    /// field being made.
    #[test]
    fn a_product_taken_up_during_the_making_gets_the_field() {
        comes_back(2, || {
            let fields = SharedFields::default();
            let ask = || fields.get_or_make("one", || Ok(()), |()| Ok(loops(20_000, |i| i as f64))).unwrap();
            rayon::scope(|scope| (0..200).for_each(|_| scope.spawn(|_| assert_eq!(ask().len(), 20_000))));
            assert_eq!(held(&fields.made).len(), 1);
        });
    }

    /// A maker that fails or panics leaves the place to the next, and everybody who waited gets an answer.
    #[test]
    fn a_maker_that_fails_holds_nobody() {
        comes_back(4, || {
            let fields = SharedFields::default();
            let answers: Vec<bool> = (0..32)
                .into_par_iter()
                .map(|_| fields.get_or_make("one", || Ok(()), |()| Err(WrfError::Compute("no".into()))).is_ok())
                .collect();
            assert!(answers.iter().all(|got| !got));
            let hook = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fields.get_or_make("one", || Ok(()), |()| panic!("on purpose"));
            }));
            assert!(hook.is_err());
            assert_eq!(*fields.get_or_make("one", || Ok(()), |()| Ok(vec![1.0])).unwrap(), vec![1.0]);
        });
    }

    /// Every diagnostic of a band of rows of the real file `WRF_CORE_TEST_WRFOUT` names, all at once and in another order
    /// each time, `WRF_CORE_TEST_ROUNDS` times on pools of the threads `WRF_CORE_TEST_THREADS` lists: nothing stands
    /// still, no field is made twice, and every number is the one a lone thread gives.
    #[cfg(feature = "pure-rust-reader")]
    #[test]
    #[ignore = "reads the wrfout named by WRF_CORE_TEST_WRFOUT"]
    fn all_diagnostics_of_a_real_frame_come_back_on_any_number_of_threads() {
        use crate::{getvar, ComputeOpts, WrfFile};
        let given = |name: &str, or: &str| std::env::var(name).unwrap_or_else(|_| or.to_string());
        let path = given("WRF_CORE_TEST_WRFOUT", "");
        let rounds: usize = given("WRF_CORE_TEST_ROUNDS", "5").parse().unwrap();
        let names: Vec<&str> = crate::variables::VARS.iter().map(|var| var.name).filter(|name| !name.contains("ecape")).filter(|name| *name != "ncape").collect();
        assert!(names.len() % 37 != 0, "every name comes up");
        let sum = |file: &WrfFile, name: &str| match getvar(file, name, Some(0), &ComputeOpts::default()) {
            Ok(field) => field.data.iter().fold(field.data.len() as u64, |sum, value| sum.rotate_left(5) ^ value.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            Err(error) => error.to_string().len() as u64,
        };
        let frame = WrfFile::open(&path).unwrap();
        let rows = frame.ny / 2..frame.ny / 2 + 12;
        let lone = frame.open_band(rows.clone()).unwrap();
        let alone: Vec<u64> = names.iter().map(|name| sum(&lone, name)).collect();
        drop(lone);
        for threads in given("WRF_CORE_TEST_THREADS", "40,10,2,1").split(',') {
            let (path, rows, names, alone) = (path.clone(), rows.clone(), names.clone(), alone.clone());
            comes_back(threads.parse().unwrap(), move || {
                let frame = WrfFile::open(&path).unwrap();
                for round in 0..rounds {
                    let band = frame.open_band(rows.clone()).unwrap();
                    (0..names.len()).into_par_iter().with_max_len(1).for_each(|at| {
                        let at = (at * 37 + round * 11) % names.len();
                        assert_eq!(sum(&band, names[at]), alone[at], "{}", names[at]);
                    });
                    let mut made = band.fields_made();
                    made.sort();
                    let twice: Vec<_> = made.windows(2).filter(|pair| pair[0] == pair[1]).map(|pair| &pair[0]).collect();
                    assert!(twice.is_empty(), "made twice: {twice:?}");
                }
            });
        }
    }
}
