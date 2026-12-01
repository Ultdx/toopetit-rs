//! A map and a set kept in the order their keys were first inserted, as a JS `Map` and `Set` iterate (invariant 14): where the
//! oracle sums or searches in that order (a basin's heights, its shore, a pocket's mouths), a hash map's order would change the
//! last bits or the ties.

use std::hash::Hash;

use rustc_hash::FxHashMap;

/// A JS `Map`: get, set (a key set again keeps its place), iterated in insertion order. No deletion (none of its users delete).
#[derive(Debug, Clone)]
pub struct OrderedMap<K, V> {
    entries: Vec<(K, V)>,
    index: FxHashMap<K, usize>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        Self { entries: Vec::new(), index: FxHashMap::default() }
    }
}

impl<K: Copy + Eq + Hash, V> OrderedMap<K, V> {
    #[inline]
    pub fn get(&self, k: &K) -> Option<&V> {
        self.index.get(k).map(|&i| &self.entries[i].1)
    }
    #[inline]
    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        self.index.get(k).map(|&i| &mut self.entries[i].1)
    }
    #[inline]
    pub fn contains_key(&self, k: &K) -> bool {
        self.index.contains_key(k)
    }
    /// The value of `k`, made with `make` at the end of the order when it is new.
    pub fn get_or_insert_with(&mut self, k: K, make: impl FnOnce() -> V) -> &mut V {
        let i = match self.index.get(&k) {
            Some(&i) => i,
            None => {
                self.entries.push((k, make()));
                self.index.insert(k, self.entries.len() - 1);
                self.entries.len() - 1
            }
        };
        &mut self.entries[i].1
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|(k, _)| k)
    }
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }
}

/// A JS `Set`: add, has, delete, iterated in insertion order (a key deleted then added again goes to the end).
#[derive(Debug, Clone)]
pub struct OrderedSet<K> {
    /// Its keys in the order they were added, a deleted one still there until compacted (a hole: its index names another place,
    /// or none).
    list: Vec<K>,
    index: FxHashMap<K, usize>,
    holes: usize,
}

impl<K> Default for OrderedSet<K> {
    fn default() -> Self {
        Self { list: Vec::new(), index: FxHashMap::default(), holes: 0 }
    }
}

impl<K: Copy + Eq + Hash> OrderedSet<K> {
    /// Adds `k` (at the end of the order); false when it was there.
    #[inline]
    pub fn insert(&mut self, k: K) -> bool {
        if self.index.contains_key(&k) {
            return false;
        }
        self.list.push(k);
        self.index.insert(k, self.list.len() - 1);
        true
    }
    #[inline]
    pub fn contains(&self, k: &K) -> bool {
        self.index.contains_key(k)
    }
    pub fn remove(&mut self, k: &K) -> bool {
        if self.index.remove(k).is_none() {
            return false;
        }
        self.holes += 1;
        if self.holes > 32 && self.holes > self.index.len() {
            self.compact();
        }
        true
    }
    fn compact(&mut self) {
        let mut list = Vec::with_capacity(self.index.len());
        for (i, &k) in self.list.iter().enumerate() {
            if self.index.get(&k) == Some(&i) {
                list.push(k);
            }
        }
        self.index.clear();
        for (i, &k) in list.iter().enumerate() {
            self.index.insert(k, i);
        }
        self.list = list;
        self.holes = 0;
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
    pub fn clear(&mut self) {
        self.list.clear();
        self.index.clear();
        self.holes = 0;
    }
    /// Its keys in order.
    pub fn iter(&self) -> impl Iterator<Item = &K> + '_ {
        self.list.iter().enumerate().filter(|&(i, k)| self.index.get(k) == Some(&i)).map(|(_, k)| k)
    }
    /// Its keys in order, copied (to go through while it changes, as a JS loop over `[...set]`).
    pub fn to_vec(&self) -> Vec<K> {
        self.iter().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_keeps_the_order_of_a_js_set() {
        let mut s = OrderedSet::default();
        for k in [3, 1, 2, 1] {
            s.insert(k);
        }
        s.remove(&3);
        s.insert(3);
        assert_eq!(s.to_vec(), vec![1, 2, 3]);
        for k in 10..100 {
            s.insert(k);
        }
        for k in 10..90 {
            s.remove(&k);
        }
        s.remove(&1);
        s.insert(1);
        let v = s.to_vec();
        assert_eq!(&v[..3], &[2, 3, 90]);
        assert_eq!(*v.last().unwrap(), 1);
        assert_eq!(s.len(), v.len());
    }
}
