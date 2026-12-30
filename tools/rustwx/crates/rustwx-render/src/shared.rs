//! A list many maps hold at once: the grid's projected positions, the base map's lines and its fills.
//!
//! Every product of a domain is drawn on the same grid with the same base map. Each request used to carry a copy of its
//! own, and drawing copied it a second time. A clone of a [`SharedVec`] is another handle on the one list; a change
//! through one handle copies the list first, so no other map sees it.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

pub struct SharedVec<T>(Arc<Vec<T>>);

impl<T> SharedVec<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether both handles hold the one list. Two lists of equal contents that were made apart are not the same.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl<T: Clone> SharedVec<T> {
    /// The list itself: moved out when this is the last handle, copied otherwise.
    pub fn into_vec(self) -> Vec<T> {
        Arc::try_unwrap(self.0).unwrap_or_else(|shared| (*shared).clone())
    }
}

impl<T> Clone for SharedVec<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Default for SharedVec<T> {
    fn default() -> Self {
        Self(Arc::new(Vec::new()))
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for SharedVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl<T> Deref for SharedVec<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T: Clone> DerefMut for SharedVec<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        Arc::make_mut(&mut self.0)
    }
}

impl<T> From<Vec<T>> for SharedVec<T> {
    fn from(list: Vec<T>) -> Self {
        Self(Arc::new(list))
    }
}

impl<T> From<Arc<Vec<T>>> for SharedVec<T> {
    fn from(list: Arc<Vec<T>>) -> Self {
        Self(list)
    }
}

impl<T> From<SharedVec<T>> for Arc<Vec<T>> {
    fn from(list: SharedVec<T>) -> Self {
        list.0
    }
}

impl<T> FromIterator<T> for SharedVec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        Vec::from_iter(items).into()
    }
}

impl<'a, T> IntoIterator for &'a SharedVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, T: Clone> IntoIterator for &'a mut SharedVec<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        Arc::make_mut(&mut self.0).iter_mut()
    }
}

impl<T: Clone> IntoIterator for SharedVec<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}

impl<T: PartialEq> PartialEq for SharedVec<T> {
    fn eq(&self, other: &Self) -> bool {
        *self.0 == *other.0
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for SharedVec<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        *self.0 == *other
    }
}

impl<T: Serialize> Serialize for SharedVec<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for SharedVec<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::deserialize(deserializer).map(Self::from)
    }
}

/// Whether two lists of numbers are the same bit for bit (a NaN equals itself, 0 is not -0). Read in blocks, so the
/// compiler compares many at a time: a list as long as the lower 48 at 3 km takes about a millisecond.
pub(crate) fn same_bits<T: Bits>(a: &[T], b: &[T]) -> bool {
    a.len() == b.len()
        && (std::ptr::eq(a, b)
            || a.chunks(1024)
                .zip(b.chunks(1024))
                .all(|(a, b)| a.iter().zip(b).fold(0u64, |differ, (a, b)| differ | (a.bits() ^ b.bits())) == 0))
}

pub(crate) trait Bits: Copy {
    fn bits(self) -> u64;
}
impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}
impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_through_one_handle_is_not_seen_by_the_other() {
        let one: SharedVec<f64> = vec![1.0, 2.0].into();
        let mut two = one.clone();
        assert!(one.is_same(&two));
        two.push(3.0);
        assert_eq!((one.len(), two.len()), (2, 3));
        assert!(!one.is_same(&two));
        assert_eq!(serde_json::to_string(&two).unwrap(), "[1.0,2.0,3.0]");
        assert_eq!(serde_json::from_str::<SharedVec<f64>>("[1.0,2.0,3.0]").unwrap(), two);
    }

    #[test]
    fn numbers_are_compared_bit_for_bit() {
        let mut a = vec![f64::NAN; 3000];
        a[2999] = 0.0;
        let mut b = a.clone();
        assert!(same_bits(&a, &b));
        b[2999] = -0.0;
        assert!(!same_bits(&a, &b));
        assert!(!same_bits(&a, &b[..2999]));
    }
}
