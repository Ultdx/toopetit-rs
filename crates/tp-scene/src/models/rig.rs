//! A model's skeleton, one for every model made from another: its clips are megabytes of text, and as much once decoded.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::SkeletonJson;
use super::skeleton::SkeletonData;

/// A skeleton as stored, and as its actors read it once one of them has asked for it. Cloned, it is the same one; changed, it is a copy of its own.
#[derive(Debug, Clone)]
pub struct Rig(Arc<Held>);

#[derive(Debug)]
struct Held {
    stored: SkeletonJson,
    decoded: OnceLock<Arc<SkeletonData>>,
}

impl Rig {
    /// Its bones and clips out of their text: decoded at the first asking.
    pub fn data(&self) -> Arc<SkeletonData> {
        Arc::clone(self.0.decoded.get_or_init(|| Arc::new(super::pose::decode(&self.0.stored))))
    }

    /// Whether both are one, not only alike.
    pub fn same(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }

    /// `rig` made one with the first of `known` that is alike.
    pub fn share<'a>(rig: &mut Self, known: impl IntoIterator<Item = &'a Self>) {
        if let Some(k) = known.into_iter().find(|k| **k == *rig) {
            *rig = k.clone();
        }
    }
}

impl From<SkeletonJson> for Rig {
    fn from(stored: SkeletonJson) -> Self {
        Self(Arc::new(Held { stored, decoded: OnceLock::new() }))
    }
}

// (what is changed is decoded anew)
impl Clone for Held {
    fn clone(&self) -> Self {
        Self { stored: self.stored.clone(), decoded: OnceLock::new() }
    }
}

impl Deref for Rig {
    type Target = SkeletonJson;
    fn deref(&self) -> &SkeletonJson {
        &self.0.stored
    }
}

impl DerefMut for Rig {
    fn deref_mut(&mut self) -> &mut SkeletonJson {
        let held = Arc::make_mut(&mut self.0);
        held.decoded = OnceLock::new();
        &mut held.stored
    }
}

impl PartialEq for Rig {
    fn eq(&self, o: &Self) -> bool {
        self.same(o) || self.0.stored == o.0.stored
    }
}

impl Serialize for Rig {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.stored.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Rig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        SkeletonJson::deserialize(d).map(Self::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::pose::{decode_skeleton, skeleton_data};

    #[test]
    fn a_model_made_from_another_has_its_skeleton_until_it_changes_it() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/models/human.vox.json.gz");
        let first = crate::models::read_baked(&std::fs::read(path).unwrap(), "human").unwrap().model;
        let clips = first.skeleton.as_ref().unwrap().clips.len();
        let mut second = first.clone();
        assert!(Arc::ptr_eq(&skeleton_data(&first).unwrap(), &skeleton_data(&second).unwrap()), "one skeleton for both");
        assert_eq!(*skeleton_data(&first).unwrap(), decode_skeleton(&first).unwrap());
        // (a clip of its own: the first does not have it, its actors do)
        let rig = second.skeleton.as_mut().unwrap();
        let mut more = rig.clips[0].clone();
        more.name = "another".to_string();
        rig.clips.push(more);
        assert_eq!(first.skeleton.as_ref().unwrap().clips.len(), clips);
        assert_eq!(skeleton_data(&first).unwrap().clips.len(), clips);
        assert_eq!(skeleton_data(&second).unwrap().clips.last().unwrap().name, "another");
        assert!(first != second);
        // (the same file read twice: made one)
        let mut third = crate::models::read_baked(&std::fs::read(path).unwrap(), "third").unwrap().model;
        let (rig, known) = (third.skeleton.as_mut().unwrap(), [second.skeleton.as_ref().unwrap(), first.skeleton.as_ref().unwrap()]);
        assert!(!rig.same(known[1]));
        Rig::share(rig, known);
        assert!(rig.same(known[1]) && !rig.same(known[0]));
        // (written and read again as it was)
        let text = serde_json::to_string(&first).unwrap();
        assert_eq!(serde_json::from_str::<crate::models::ModelData>(&text).unwrap().skeleton, first.skeleton);
    }
}
