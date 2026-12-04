//! Stable per-item seeds for a handwriting request.
use anyhow::Result;

#[derive(Clone, Copy)]
pub struct Seeds {
    base: u64,
    offset: u64,
}

impl Seeds {
    pub fn random_base() -> Result<u64> {
        let mut bytes = [0; 8];
        getrandom::fill(&mut bytes)
            .map_err(|error| anyhow::anyhow!("Generate handwriting seed: {error}"))?;
        // Keep random bases exactly representable in MCP clients that use JSON doubles.
        Ok(u64::from_le_bytes(bytes) & ((1 << 53) - 1))
    }

    pub fn new(base: u64) -> Self {
        Self { base, offset: 0 }
    }

    pub fn for_object(self, index: usize) -> Self {
        // Reserve a separate range of segment indices for each positioned object.
        Self {
            offset: (index as u64) << 32,
            ..self
        }
    }

    pub fn item(self, index: usize) -> u64 {
        // SplitMix64 finalizer: a bijection over indices, mapping zero to zero.
        // Keep the caller's exact seed for a single item in the first position.
        let mut key = self.offset + index as u64;
        key = (key ^ (key >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        key = (key ^ (key >> 27)).wrapping_mul(0x94d049bb133111eb);
        self.base ^ key ^ (key >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn same_base_replays_and_each_item_has_its_own_seed() {
        for base in [0, 42, u64::MAX] {
            let seeds = Seeds::new(base);
            let assigned: Vec<_> = (0..5)
                .flat_map(|object| {
                    (0..10).map(move |segment| seeds.for_object(object).item(segment))
                })
                .collect();
            assert_eq!(assigned[0], base);
            assert_eq!(
                assigned.iter().collect::<HashSet<_>>().len(),
                assigned.len()
            );
            assert_eq!(assigned[12], Seeds::new(base).for_object(1).item(2));
        }
    }

    #[test]
    fn default_bases_are_random_and_json_safe() {
        let a = Seeds::random_base().unwrap();
        let b = Seeds::random_base().unwrap();
        assert_ne!(a, b);
        assert!(a < 1 << 53 && b < 1 << 53);
    }
}
