//! Local Iraq learner's fallback when a disabled structure cannot be sold.
//! Decide from the exact same public rows sent to that seat. No Simulation
//! reference, enemy state, scenario identity, coordinates or seat IDs.
const GRACE: u64 = 480;

#[derive(Default)]
pub struct LastStand {
    start: Option<u64>,
    last: Option<u64>,
    balance: u64,
    assets: Vec<String>,
    sent: bool,
}

fn passive(code: &str) -> bool {
    matches!(code, "NAPOWR" | "NAREFN" | "NARADR" | "NATECH" | "NANRCT" | "NAINDP" | "NADEPT")
}

fn stranded(rows: &str) -> Option<(u64, Vec<String>, usize)> {
    let mut cash = None;
    let mut buildings = Vec::new();
    let mut sales = 0;
    for row in rows.lines() {
        let mut fields = row.split('\t');
        match fields.next()? {
            "p" => cash = Some(fields.next()?.parse().ok()?),
            "o" => {
                // The wire format is o, id, x, y, category, type, hp, max, ...
                if fields.nth(3)? != "building" { return None; }
                let code = fields.next()?;
                if !passive(code) || fields.any(|f| matches!(f, "garrison" | "cargo" | "transport")) {
                    return None;
                }
                buildings.push(code.to_owned());
            }
            "L" | "q" | "w" | "W" => return None,
            "a" => match fields.next()? {
                "sell" => sales += 1,
                "repair" | "sell_wall" => (),
                _ => return None,
            },
            _ => (),
        }
    }
    // Prefer the standard bot's normal sale of all remaining buildings.
    if buildings.is_empty() || sales >= buildings.len() { return None; }
    Some((cash?, buildings, sales))
}

impl LastStand {
    pub fn decide(&mut self, frame: u64, rows: &str, idle: bool) -> bool {
        if self.sent { return false; }
        let Some((credits, assets, offers)) = idle.then(|| stranded(rows)).flatten() else {
            self.start = None;
            return false;
        };
        if self.last != frame.checked_sub(16) || credits > self.balance || self.assets != assets {
            self.start = None;
        }
        self.last = Some(frame);
        self.balance = credits;
        self.assets = assets;
        let start = *self.start.get_or_insert(frame);
        if frame.saturating_sub(start) < GRACE { return false; }
        self.sent = true;
        eprintln!("learnerResign start={start} frame={frame} credits={credits} offers={offers} assets={}",
                  self.assets.join(","));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const EMPTY: &str = "p\t20\t0\t0\no\t1\t2\t3\tbuilding\tNAPOWR\t100\t100\n";
    #[test]
    fn stranded_only() {
        let mut bot = LastStand::default();
        for f in (0..480).step_by(16) { assert!(!bot.decide(f, EMPTY, true)); }
        assert!(bot.decide(480, EMPTY, true));
        assert!(!bot.decide(496, EMPTY, true));
        assert!(stranded(&format!("{EMPTY}o\t2\t3\t4\tbuilding\tNAREFN\t1\t2\na\tsell\t2\t0\t0")).is_some());
    }
    #[test]
    fn preserve_any_recovery() {
        for block in ["L\t2", "a\tsell\t1", "a\tattack", "a\tundeploy", "a\tproduce", "q\tbuilding",
                      "W\tnuke", "w\tthing", "o\t2\t0\t1\tvehicle\tHARV", "o\t3\t0\t1\tinfantry\tE2",
                      "o\t2\t1\t0\tbuilding\tNACNST", "o\t3\t0\t1\tbuilding\tNAHAND",
                      "o\t2\t1\t2\tbuilding\tCAOILD", "o\t2\t1\t2\tbuilding\tTESLA"] {
            assert!(stranded(&format!("{EMPTY}{block}\n")).is_none(),"{block}");
        }
        assert!(stranded("p\t40\t0\t0\n").is_none());
    }
    #[test]
    fn require_continuous_empty_views() {
        for condition in 0..5 {
            let mut bot = LastStand::default();
            for f in (0..480).step_by(16) { assert!(!bot.decide(f, EMPTY, true)); }
            match condition {
                0 => assert!(!bot.decide(480, &EMPTY.replace("20","25"), true)),
                1 => assert!(!bot.decide(480, EMPTY, false)),
                2 => assert!(!bot.decide(480, &EMPTY.replace("NAPOWR","NARADR"), true)),
                3 => assert!(!bot.decide(480, &format!("{EMPTY}q\tbuilding\n"), true)),
                _ => (), // missed callback
            }
            assert!(!bot.decide(496, EMPTY, true));
        }
    }
}
