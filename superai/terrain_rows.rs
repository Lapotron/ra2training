//! Keep the exact public data, not a rendered copy, during per-seat terrain differencing.
//! The host still checks each cell's live visibility, overlay, occupancy, and zones.
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ground {
    pub level: u8,
    pub deck: u8,
    pub blocked: u8,
    pub mask: u8,
    pub ore: i32,
    pub zones: Option<[i32; 13]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Stamp {
    pub land: u8,
    pub marks: String,
    pub ground: Option<Ground>,
}

impl fmt::Display for Stamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.land, self.marks)?;
        if let Some(g) = &self.ground {
            write!(f, "\tground\t{}\t{}\t{}\t{}\t{}", g.level, g.deck, g.blocked, g.mask, g.ore)?;
            if let Some(zones) = &g.zones {
                for z in zones { write!(f, "\t{z}")?; }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_preserves_order_and_sentinels() {
        let mut t = Stamp { land: 5, marks: "\tgems\tobject\tTREE01".into(), ground: None };
        assert_eq!(t.to_string(), "5\tgems\tobject\tTREE01");
        t.ground = Some(Ground { level: 7, deck: 2, blocked: 1, mask: 255, ore: -1, zones: None });
        assert_eq!(t.to_string(), "5\tgems\tobject\tTREE01\tground\t7\t2\t1\t255\t-1");
        t.ground.as_mut().unwrap().zones = Some([1,-1,2,3,4,5,6,7,8,9,10,11,12]);
        assert_eq!(t.to_string(), "5\tgems\tobject\tTREE01\tground\t7\t2\t1\t255\t-1\t1\t-1\t2\t3\t4\t5\t6\t7\t8\t9\t10\t11\t12");
    }
}
