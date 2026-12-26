//! The one name for a fusion category shared by every layer above the algebra.
//!
//! The surface `fusion category` declaration, tensor-network statements and Core carriers all
//! resolve to [`FusionCat`]; the exact symbols it stands for are computed from it in one
//! place, `weyl-symtft`.

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

/// A fusion category the library knows how to build. Groups are held by their canonical name
/// ([`weyl_group::canonical_group_name`]), so equal categories compare equal.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FusionCat {
    Fibonacci,
    Ising,
    Semion,
    /// `Rep(G)`.
    Rep(SmolStr),
    /// `Vec(G)`.
    Vec(SmolStr),
    /// `Vec_G^ω`: `Vec(G)` with the associator of the generator of `H³(G, U(1))`.
    TwistedVec(SmolStr),
}

/// The library's categories that take no argument.
const PLAIN: [(&str, FusionCat); 3] = [
    ("Fibonacci", FusionCat::Fibonacci),
    ("Ising", FusionCat::Ising),
    ("Semion", FusionCat::Semion),
];

/// The library's categories of a finite group.
type OfGroup = fn(SmolStr) -> FusionCat;
const OF_GROUP: [(&str, OfGroup); 2] = [("Vec", FusionCat::Vec), ("Rep", FusionCat::Rep)];

impl FusionCat {
    /// The category written `head` or `head(group)`.
    pub fn from_spelling(head: &str, group: Option<&str>) -> Option<Self> {
        match group {
            None => PLAIN
                .iter()
                .find_map(|(name, cat)| (*name == head).then(|| cat.clone())),
            Some(group) => OF_GROUP.iter().find_map(|(name, of)| {
                (*name == head).then(|| of(weyl_group::canonical_group_name(group).into()))
            }),
        }
    }

    pub fn twisted_vec(group: &str) -> Self {
        Self::TwistedVec(weyl_group::canonical_group_name(group).into())
    }
}

impl std::fmt::Display for FusionCat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rep(group) => write!(f, "Rep({group})"),
            Self::Vec(group) => write!(f, "Vec({group})"),
            Self::TwistedVec(group) => write!(f, "Vec_{group}^ω"),
            plain => {
                let (name, _) = PLAIN
                    .iter()
                    .find(|(_, cat)| cat == plain)
                    .ok_or(std::fmt::Error)?;
                f.write_str(name)
            }
        }
    }
}

/// How a program refers to a fusion category: one of the library's, or one it declared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FusionCatRef {
    Known(FusionCat),
    /// Another declared category.
    Named(SmolStr),
}

impl FusionCatRef {
    /// Read `head` or `head(group)`; a bare name outside the library refers to a declaration.
    pub fn from_spelling(head: &str, group: Option<&str>) -> Self {
        FusionCat::from_spelling(head, group)
            .map_or_else(|| Self::Named(SmolStr::new(head)), Self::Known)
    }
}

impl std::fmt::Display for FusionCatRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Known(cat) => cat.fmt(f),
            Self::Named(name) => f.write_str(name),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_categories_have_one_representation() {
        let z2 = FusionCat::from_spelling("Vec", Some("Z2"));
        assert_eq!(z2, FusionCat::from_spelling("Vec", Some("ℤ₂")));
        assert_eq!(z2, FusionCat::from_spelling("Vec", Some("Z_2")));
        assert_eq!(z2.unwrap().to_string(), "Vec(Z2)");
        assert_eq!(
            FusionCat::from_spelling("Vec", Some("V4")),
            FusionCat::from_spelling("Vec", Some("ℤ₂ × ℤ₂"))
        );
        assert_eq!(
            FusionCat::from_spelling("Fibonacci", None)
                .unwrap()
                .to_string(),
            "Fibonacci"
        );
        assert_eq!(
            FusionCatRef::from_spelling("mine", None),
            FusionCatRef::Named("mine".into())
        );
    }
}
