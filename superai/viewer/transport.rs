// The build prepends the native ReplayBar / ReplayTime geometry and pointer
// capture from the user's VERA20K checkout. Only file playback opts into this.
#[derive(Default)]
pub struct Transport {
    input: Controls,
    speed_step: u8,
    // A press and release without pointer movement is a chapter click.
    // A moved slider uses only native minute snapping until the next press.
    click: Option<(i32, i32)>,
    pub total: usize,
    pub rate: usize,
    pub target: Option<usize>,
    pub progress: Option<usize>,
    pub marks: Vec<usize>,
    pub battles: Vec<usize>,
    pub hover: Option<(i32, i32)>,
}

impl Transport {
    pub fn speed(&self) -> usize {
        1 << self.speed_step
    }

    pub fn buttons(&self, bar: ReplayBar) -> Vec<(i32, i32, ReplayButton)> {
        use ReplayButton::*;
        let mut buttons = bar.buttons().to_vec();
        let (left, width, _) = buttons[2];
        let mut next = left + width + 3;
        let limit = bar.left + bar.width - 129;
        // Keep navigation pairs together when there isn't room for every button.
        for group in [
            &[(38, Fast)][..],
            &[(46, Mark)],
            &[(26, PrevMark), (26, NextMark)],
            &[(43, BackTen), (43, ForwardTen)],
        ] {
            let span = group.iter().map(|(width, _)| width + 3).sum::<i32>() - 3;
            if next + span > limit {
                break;
            }
            for &(width, command) in group {
                buttons.push((next, width, command));
                next += width + 3;
            }
        }
        buttons
    }

    fn chapters(&self) -> impl Iterator<Item = (usize, &'static str)> + '_ {
        self.marks.iter().map(|&frame| (frame, "Mark"))
            .chain(self.battles.iter().map(|&frame| (frame, "Battle")))
            .filter(|&(frame, _)| frame <= self.total)
    }

    fn track_at(&self, bar: ReplayBar, time: ReplayTime, x: i32) -> (usize, &'static str) {
        let native = bar.pointer_index(x, time);
        // Keep both endpoints reachable. At equal pixel distance prefer the
        // nearest recording time, then a personal bookmark over a battle.
        if x > bar.x_at(0, time.total) && x < bar.x_at(time.total, time.total) {
            let nearest = self.chapters()
                .map(|(frame, label)| (bar.x_at(frame, time.total).abs_diff(x), frame, label))
                .filter(|&(distance, _, _)| distance <= 3)
                .min_by_key(|&(distance, frame, label)| (distance, frame.abs_diff(native), label != "Mark"));
            if let Some((_, frame, label)) = nearest {
                return (frame, label);
            }
        }
        (native, "Seek")
    }

    pub fn preview(&self, bar: ReplayBar, time: ReplayTime) -> Option<(usize, &'static str)> {
        if !time.can_seek {
            return None;
        }
        if let Some(index) = self.input.drag {
            if self.click.is_none() {
                return Some((index, "Seek"));
            }
        }
        let (x, y) = self.hover?;
        if !bar.contains(x, y) || y < bar.top + bar.height - 19 {
            return None;
        }
        Some(self.track_at(bar, time, x))
    }

    pub fn blocked(&self) -> bool {
        self.input.paused || self.target.is_some() || self.input.drag.is_some()
    }

    pub fn time(&self, tick: u64) -> ReplayTime {
        let position = (tick as usize).min(self.total);
        ReplayTime {
            position,
            shown: self.input.drag.or(self.target).unwrap_or(position),
            total: self.total,
            rate: self.rate.max(1),
            paused: self.input.paused || (position == self.total && self.target.is_none()),
            seeking: self.target.is_some(),
            dragging: self.input.drag.is_some(),
            can_seek: self.total > 0,
            failed: self.input.error.is_some(),
        }
    }

    pub fn button(&mut self, tick: u64, button: ReplayButton) {
        let time = self.time(tick);
        if button == ReplayButton::Fast {
            self.speed_step = (self.speed_step + 1) % 6;
            return;
        }
        if button == ReplayButton::Mark {
            if time.can_seek {
                if self.marks.contains(&time.shown) {
                    self.marks.retain(|&frame| frame != time.shown);
                } else {
                    self.marks.push(time.shown);
                    self.marks.sort_unstable();
                }
            }
            return;
        }
        self.input.error = None;
        self.click = None;
        self.input.drag = None;
        let goal = match button {
            ReplayButton::Fast | ReplayButton::Mark => unreachable!(),
            ReplayButton::BackTen => time.shown.saturating_sub(time.rate * 10),
            ReplayButton::ForwardTen => time.shown.saturating_add(time.rate * 10),
            ReplayButton::PrevMark => self.chapters().map(|c| c.0)
                .filter(|&frame| frame < time.shown).max().unwrap_or(0),
            ReplayButton::NextMark => self.chapters().map(|c| c.0)
                .filter(|&frame| frame > time.shown).min().unwrap_or(time.total),
            ReplayButton::PlayPause if time.position == self.total && !time.seeking => {
                self.input.paused = false;
                0
            }
            ReplayButton::PlayPause => {
                self.input.paused = !self.input.paused;
                return;
            }
            ReplayButton::Back => time.shown.saturating_sub(time.rate * 60),
            ReplayButton::Forward => time.shown.saturating_add(time.rate * 60),
            ReplayButton::Start => 0,
            ReplayButton::End => time.total,
            ReplayButton::Previous => {
                self.input.paused = true;
                time.shown.saturating_sub(1)
            }
            ReplayButton::Next => {
                self.input.paused = true;
                time.shown.saturating_add(1)
            }
            ReplayButton::Seek(index) => index,
        };
        self.target = Some(goal.min(self.total));
    }

    pub fn pointer(&mut self, bar: ReplayBar, tick: u64, pos: (f32, f32), press: Option<bool>) -> bool {
        let time = self.time(tick);
        let (x, y) = (pos.0 as i32, pos.1 as i32);
        let inside = bar.contains(x, y);
        self.hover = inside.then_some((x, y));
        if self.click != Some((x, y)) {
            self.click = None;
        }
        let track = inside && y >= bar.top + bar.height - 19 && time.can_seek;
        let index = if track && (self.click.is_some() || (!time.dragging && press == Some(true))) {
            self.track_at(bar, time, x).0
        } else {
            bar.pointer_index(x, time)
        };
        match self.input.route(inside, index, press) {
            BarInput::Pass => return false,
            BarInput::Take => {}
            BarInput::Seek => self.button(tick, ReplayButton::Seek(index)),
            BarInput::Press => {
                if track {
                    self.click = Some((x, y));
                    self.input.drag = Some(index);
                } else if (bar.top + 4..=bar.top + bar.height - 20).contains(&y)
                    && let Some((_, _, button)) = self.buttons(bar).into_iter()
                        .find(|&(left, width, _)| (left..left + width).contains(&x))
                {
                    self.button(tick, button);
                }
            }
        }
        true
    }

    pub fn cancel_drag(&mut self) {
        self.input.drag = None;
        self.input.held = false;
        self.hover = None;
        self.click = None;
    }

    pub fn fail(&mut self, error: String) {
        self.cancel_drag();
        self.target = None;
        self.input.paused = true;
        self.input.error = Some(error);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReplayButton::*;

    #[test]
    fn drag_previews_only_and_clamps_to_viewport() {
        let bar = ReplayBar::new((0, 0, 860, 600), 12).unwrap();
        let mut t = Transport { total: 5400, rate: 45, ..Default::default() };
        let y = (bar.top + bar.height - 10) as f32;
        assert!(!t.pointer(bar, 20, (0., y), Some(true)));
        assert!(!t.pointer(bar, 20, (430., y), Some(false)));
        assert!(t.pointer(bar, 20, (430., y), Some(true)));
        assert_eq!(t.time(20).shown, 2700);
        assert!(t.pointer(bar, 20, (1500., 5.), None));
        assert_eq!(t.time(20).shown, 5400);
        assert!(t.target.is_none() && t.blocked());
        assert!(t.pointer(bar, 20, (-10., 5.), Some(false)));
        assert_eq!(t.target.take(), Some(0));
        assert!(!t.blocked());
        t.pointer(bar, 20, (430., y), Some(true));
        t.cancel_drag();
        assert!(!t.blocked());
    }

    #[test]
    fn plain_click_commits_one_jump_and_leaves_speed_and_pause_untouched() {
        let bar=ReplayBar::new((0,0,900,710),14).unwrap();
        let mut t = Transport { total: 28000, rate: 45, ..Default::default() };
        t.button(30,Fast);
        t.button(30,Fast);
        t.button(30,PlayPause);
        let y=(bar.top+bar.height-9) as f32;
        for x in [616,192,510] {
            let dest=bar.pointer_index(x,t.time(30));
            assert!(t.pointer(bar,30,(x as f32,y),Some(true)));
            assert!(t.pointer(bar,30,(x as f32,y),Some(false)));
            assert_eq!(t.target,Some(dest));
            assert_eq!(t.speed(),4);
            assert!(t.time(30).paused);
        }
    }

    #[test]
    fn pause_survives_bidirectional_seeks_and_keyboard_step() {
        let mut t = Transport { total: 5500, rate: 45, ..Default::default() };
        t.button(0, PlayPause);
        t.button(0, Forward);
        assert_eq!(t.target.take(), Some(2700));
        assert!(t.blocked());
        t.button(2700, Back);
        assert_eq!(t.target.take(), Some(0));
        assert!(t.blocked());
        t.button(0, PlayPause);
        t.button(0, End);
        assert_eq!(t.target.take(), Some(5500));
        t.button(5500, PlayPause);
        assert_eq!(t.target.take(), Some(0));
        assert!(!t.blocked());
        t.button(0, Next);
        assert_eq!(t.target.take(), Some(1));
        assert!(t.blocked());
        assert_eq!(t.time(1).clock(t.total), "02:02");
    }

    #[test]
    fn speed_and_ten_second_controls_preserve_pause_and_pending_goal() {
        let mut t = Transport { total: 5500, rate: 45, ..Default::default() };
        t.button(20, PlayPause);
        t.button(20, BackTen);
        assert_eq!(t.target, Some(0));
        t.button(20, ForwardTen);
        assert_eq!(t.target, Some(450));
        assert_eq!(t.speed(), 1);
        for speed in [2, 4, 8, 16, 32, 1] {
            t.button(20, Fast);
            assert_eq!(t.speed(), speed);
            assert_eq!(t.target, Some(450));
            assert!(t.time(20).paused);
        }
        t.target = None;
        t.button(5400, ForwardTen);
        assert_eq!(t.target, Some(5500));
    }

    #[test]
    fn navigation_merges_chapters_and_bookmarks_at_the_displayed_frame() {
        let mut t = Transport { total: 5500, rate: 45,
            battles: vec![802, 340, 802, 5501], ..Default::default() };
        t.button(401, Mark);
        t.button(340, Mark);
        assert_eq!(t.marks, [340, 401]);
        assert!(!t.blocked());
        t.button(0, NextMark);
        assert_eq!(t.target, Some(340));
        t.button(0, NextMark);
        assert_eq!(t.target, Some(401));
        t.button(0, Mark);
        assert_eq!(t.marks, [340]);
        assert_eq!(t.target, Some(401));
        t.button(0, NextMark);
        assert_eq!(t.target, Some(802));
        t.button(0, NextMark);
        assert_eq!(t.target, Some(5500));
        for frame in [802, 340, 0] {
            t.button(0, PrevMark);
            assert_eq!(t.target, Some(frame));
        }
    }

    #[test]
    fn buttons_fit_clock_and_match_hit_rectangles() {
        for width in [328, 370, 408, 465, 519, 860] {
            let bar = ReplayBar::new((10, 12, width, 600), 12).unwrap();
            let mut t = Transport { total: 8000, rate: 45, ..Default::default() };
            let buttons = t.buttons(bar);
            assert_eq!(&buttons[..3], &bar.buttons());
            if width == 860 { assert_eq!(buttons.len(), 9); }
            if width == 328 { assert_eq!(buttons.len(), 3); }
            for &(left, w, action) in &buttons {
                assert!(left + w <= bar.left + bar.width - 129);
                let x = (left + w/2) as f32;
                if action == Fast {
                    for (dy, speed) in [(3, 1), (4, 2), (bar.height - 20, 4)] {
                        let pos = (x, (bar.top + dy) as f32);
                        assert!(t.pointer(bar, 0, pos, Some(true)));
                        assert!(t.pointer(bar, 0, pos, Some(false)));
                        assert_eq!(t.speed(), speed);
                        assert_eq!(t.preview(bar, t.time(0)), None);
                    }
                }
            }
        }
    }

    #[test]
    fn chapter_click_snaps_but_active_drag_only_snaps_to_minutes() {
        let bar = ReplayBar::new((0, 0, 860, 600), 12).unwrap();
        let mut t = Transport { total: 8000, rate: 45,
            battles: vec![1002, 1806], marks: vec![1002], ..Default::default() };
        let y = (bar.top + bar.height - 9) as f32;
        let mark = bar.x_at(1002, t.total) as f32;
        let fight = bar.x_at(1806, t.total) as f32;
        for (x, expected) in [
            (mark - 3., (1002, "Mark")),
            (mark + 4., (1040, "Seek")),
            (fight + 3., (1806, "Battle")),
        ] {
            assert!(t.pointer(bar, 10, (x, y), None));
            assert_eq!(t.preview(bar, t.time(10)), Some(expected));
            assert!(!t.blocked());
            t.pointer(bar, 10, (x, y), Some(true));
            assert_eq!(t.time(10).shown, expected.0);
            t.pointer(bar, 10, (x, y), Some(false));
            assert_eq!(t.target.take(), Some(expected.0));
        }
        t.pointer(bar, 10, (mark, y), Some(true));
        t.pointer(bar, 10, (fight, y), None);
        assert_eq!(t.preview(bar, t.time(10)), Some((1800, "Seek")));
        let minute = bar.x_at(2700, t.total) as f32;
        t.pointer(bar, 10, (minute + 1., y), None);
        assert_eq!(t.time(10).shown, 2700);
        t.pointer(bar, 10, (mark, y), Some(false));
        assert_eq!(t.target.take(), Some(1000));
        assert!(!t.pointer(bar, 10, (0., 0.), None));
        assert_eq!(t.preview(bar, t.time(10)), None);
        assert!(t.hover.is_none());
    }
}
