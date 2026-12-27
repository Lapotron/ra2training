//! Replay deck. All coordinates come from the interactive transport, including
//! the track's snapped preview. The native game font sets the compact layout.

use crate::app::match_diagnostics::{ReplayBar, ReplayButton, ReplayTime, Transport};
use crate::app::presentation::text_hud::{TextHud, rgb};
use crate::render::batch::SpriteInstance;
use crate::render::bit_font::BitFont;
use vera20k_gui::Rect;

type Ink = [u8; 3];
const EDGE: Ink = [5, 10, 12];
const STEEL: Ink = [48, 61, 66];
const LIGHT: Ink = [239, 236, 212];
const MUTED: Ink = [169, 188, 187];
const AMBER: Ink = [251, 197, 66];
const HOT: Ink = [255, 103, 75];

struct Deck<'a> {
    hud: TextHud,
    font: &'a BitFont,
    offset: [f32; 2],
}

impl Deck<'_> {
    fn at(&self, x: i32, y: i32) -> [f32; 2] {
        [x as f32 + self.offset[0], y as f32 + self.offset[1]]
    }

    fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, ink: Ink, layer: i32) {
        if w > 0 && h > 0 {
            self.hud.fill(
                Rect::new(x, y, w, h),
                self.at(x, y),
                [w as f32, h as f32],
                rgb(ink),
                0.000219 - layer as f32 * 0.0000005,
            );
        }
    }

    fn width(&self, s: &str) -> i32 {
        self.font.text_width(s) as i32
    }

    fn text(&mut self, x: i32, y: i32, s: &str, ink: Ink) {
        self.hud.text(
            Rect::new(x, y, self.width(s), self.font.cell_height() as i32),
            s,
            self.at(x, y),
            rgb(ink),
            Some((0.000210, 0)),
        );
    }

    fn button(&mut self, x: i32, y: i32, w: i32, h: i32, label: &str, ink: Ink, hover: bool) {
        let (rim, face, gloss) = if hover {
            (AMBER, [116, 46, 29], [161, 69, 40])
        } else {
            ([117, 132, 132], [32, 45, 50], [61, 76, 80])
        };
        self.fill(x, y, w, h, EDGE, 3);
        self.fill(x, y, w - 1, h - 1, rim, 4);
        self.fill(x + 1, y + 1, w - 2, h - 2, face, 5);
        self.fill(x + 1, y + 1, w - 2, h / 2 - 1, gloss, 6);
        self.fill(x + 1, y + h - 3, w - 2, 1, gloss, 6);
        let label = self.font.truncate_to_width(label, (w - 2).max(1) as u32);
        self.text(
            x + (w - self.width(&label)) / 2,
            y + (h - self.font.cell_height() as i32) / 2,
            &label,
            if hover { [255, 243, 184] } else { ink },
        );
    }

    fn tooltip(&mut self, bar: ReplayBar, at: i32, label: &str, ink: Ink) {
        let fh = self.font.cell_height() as i32;
        let label = self.font.truncate_to_width(label, (bar.width - 18) as u32);
        let w = self.width(&label) + 16;
        let h = fh + 7;
        let x = (at - w / 2).clamp(bar.left, bar.left + bar.width - w);
        let y = (bar.top - h - 4).max(0);
        self.fill(x, y, w, h, EDGE, 12);
        self.fill(x + 1, y + 1, w - 2, h - 2, [99, 112, 110], 13);
        self.fill(x + 2, y + 2, w - 4, h - 4, [12, 21, 23], 14);
        self.fill(x + 2, y + 2, 2, h - 4, ink, 15);
        self.text(x + 8, y + 3, &label, ink);
    }
}

pub(super) fn draw(
    bar: ReplayBar,
    time: ReplayTime,
    font: &BitFont,
    offset: [f32; 2],
    names: &[(&str, [u8; 3])],
    panels: &mut Vec<SpriteInstance>,
    glyphs: &mut Vec<SpriteInstance>,
    transport: &Transport,
) {
    use ReplayButton::*;
    let mut d = Deck { hud: TextHud::named("ReplayControls"), font, offset };
    d.hud.begin();
    let (x, y, w, h) = (bar.left, bar.top, bar.width, bar.height);
    let end = x + w;
    let line = y + h - 11;
    let button_h = h - 24;
    let row = y + 4 + (button_h - font.cell_height() as i32) / 2;
    let px = |frame| bar.x_at(frame, time.total);
    let played = px(time.position);
    let preview = transport.preview(bar, time);

    // Brushed metal fascia, stepped highlights and an inset instrument strip.
    d.fill(x, y, w, h, EDGE, 0);
    d.fill(x + 1, y + 1, w - 2, h - 2, STEEL, 1);
    d.fill(x + 1, y + 1, w - 2, 1, [132, 149, 147], 2);
    d.fill(x + 2, y + 2, w - 4, 1, [96, 83, 48], 2);
    d.fill(x + 2, y + 4 + button_h / 2, w - 4, h - 6 - button_h / 2, [23, 33, 37], 2);
    d.fill(x + 3, y + h - 3, w - 6, 1, [82, 73, 42], 3);
    d.fill(x + 5, y + 2, (w / 5).min(90), 1, AMBER, 3);
    d.fill(end - 5 - (w / 5).min(90), y + 2, (w / 5).min(90), 1, AMBER, 3);

    let mut info_x = x + 5;
    let mut hint = None;
    for (left, width, button) in transport.buttons(bar) {
        let hot = transport
            .hover
            .is_some_and(|(mx, my)| (left..left + width).contains(&mx) && (y..y + h - 19).contains(&my));
        let (label, help, ink) = match button {
            PlayPause if time.paused && time.position == time.total => {
                ("Play", "Restart replay  [Space]", AMBER)
            }
            PlayPause if time.paused => ("Play", "Resume  [Space]", AMBER),
            PlayPause => ("Pause", "Pause  [Space]", AMBER),
            Back => ("-60s", "Back one minute  [Page Up]", LIGHT),
            Forward => ("+60s", "Forward one minute  [Page Down]", LIGHT),
            BackTen => ("-10s", "Back ten seconds  [J]", LIGHT),
            ForwardTen => ("+10s", "Forward ten seconds  [L]", LIGHT),
            Fast => (
                match transport.speed() {
                    2 => "2x",
                    4 => "4x",
                    8 => "8x",
                    16 => "16x",
                    32 => "32x",
                    _ => "1x",
                },
                "Playback speed  [S]",
                AMBER,
            ),
            Mark if transport.marks.contains(&time.shown) => ("Clear", "Remove bookmark  [M]", HOT),
            Mark => ("Mark", "Add bookmark  [M]", AMBER),
            PrevMark => ("<|", "Previous chapter  ( [ )", AMBER),
            NextMark => ("|>", "Next chapter  ( ] )", AMBER),
            _ => continue,
        };
        if hot {
            hint = Some((left + width / 2, help));
        }
        d.button(left, y + 4, width, button_h, label, ink, hot);
        info_x = info_x.max(left + width + 5);
    }

    // Keep the clock on the right, even at the smallest supported width.
    // Additional information yields to the clock on narrow tactical viewports.
    let available = end - 8 - info_x;
    let current = time.clock(time.position);
    let total = time.clock(time.total);
    let mut clock = format!("{current} / {total}");
    if d.width(&clock) + 6 > available {
        clock = format!("{current}/{total}");
    }
    let clock_x = end - 9 - d.width(&clock);
    d.fill(clock_x - 4, y + 4, end - clock_x - 1, button_h, [67, 81, 80], 3);
    d.fill(clock_x - 4, y + 4, end - clock_x - 2, button_h - 1, EDGE, 4);
    d.text(clock_x, row, &clock, if time.seeking { AMBER } else { LIGHT });
    let mut room = clock_x - info_x - 8;
    let percentage = 100 * time.position / time.total.max(1);
    let metrics = format!("F {}   {}%", time.position, percentage);
    let compact = format!("F {}", time.position);
    for label in [&metrics, &compact] {
        let width = d.width(label);
        if width <= room {
            d.text(info_x + room - width, row, label, MUTED);
            room -= width + 10;
            break;
        }
    }
    if let &[(first, first_ink), (second, second_ink)] = names {
        let sep = "  vs  ";
        let width = d.width(first) + d.width(sep) + d.width(second);
        if width <= room {
            let left = info_x + (room - width) / 2;
            d.text(left, row, first, first_ink);
            d.text(left + d.width(first), row, sep, MUTED);
            d.text(left + d.width(first) + d.width(sep), row, second, second_ink);
        }
    }

    // Recessed channel with distinct played, preview and pending seek segments.
    d.fill(x + 8, line - 4, w - 16, 9, [79, 95, 96], 3);
    d.fill(x + 8, line - 4, w - 16, 8, EDGE, 4);
    d.fill(x + 10, line - 2, w - 20, 4, [53, 71, 75], 5);
    if time.can_seek {
        let handle = px(time.shown);
        d.fill(x + 10, line - 2, played - x - 10, 4, [194, 135, 41], 6);
        d.fill(x + 10, line - 2, played - x - 10, 2, AMBER, 7);
        if time.seeking || time.dragging {
            d.fill(played.min(handle), line - 2, (played - handle).abs(), 4, [94, 173, 197], 8);
        }
        let mut step = time.rate.max(1) * 60;
        while time.total / step > (w / 12) as usize {
            step *= 5;
        }
        for frame in (step..time.total).step_by(step) {
            d.fill(px(frame), line - 4, 1, 7, [160, 174, 167], 9);
        }
        // Battle ticks sit below the rail. Bookmarks are little pennants above.
        for &frame in &transport.battles {
            let p = px(frame);
            d.fill(p - 2, line + 3, 5, 2, HOT, 10);
            d.fill(p - 1, line, 3, 3, HOT, 10);
        }
        for &frame in &transport.marks {
            let p = px(frame);
            d.fill(p, line - 7, 1, 8, AMBER, 10);
            d.fill(p + 1, line - 7, 4, 3, AMBER, 10);
        }
        if let Some((frame, _)) = preview {
            d.fill(px(frame), line - 6, 1, 12, LIGHT, 11);
        }
        d.fill(handle - 4, line - 7, 9, 14, EDGE, 12);
        d.fill(handle - 3, line - 6, 7, 12, if time.dragging { AMBER } else { LIGHT }, 13);
        d.fill(handle - 2, line - 5, 5, 2, [255, 250, 212], 14);
        d.fill(handle, line - 2, 1, 6, [100, 92, 63], 14);
    }
    if time.failed {
        d.tooltip(bar, played, "Seek failed", HOT);
    } else if time.seeking && !time.dragging {
        let frame=transport.progress.unwrap_or(time.position).min(time.total);
        let label = format!("Seeking {}   {} / {}   Esc cancels", time.clock(time.shown), frame, time.shown);
        d.tooltip(bar, px(time.shown), &label, AMBER);
        d.fill(x + 10, y + h - 4, px(frame) - x - 10, 2, AMBER, 14);
    } else if let Some((frame, kind)) = preview {
        let label = format!("{kind}   {}   F {frame}", time.clock(frame));
        d.tooltip(bar, px(frame), &label, if kind == "Battle" { HOT } else { AMBER });
    } else if let Some((left, label)) = hint {
        d.tooltip(bar, left, label, LIGHT);
    }
    d.hud.finish(font);
    panels.extend(d.hud.boxes().copied());
    glyphs.extend(d.hud.glyphs().copied());
}
