//! Interactive file playback. The director's ordinary Arena frame transaction
//! checks every recorded command and hash, including a same-frame score tail.
use super::{check_replay, simulation, Loaded};
use crate::app::{
    AppState,
    frontend::launch::ReplayLaunchRequest,
    loading::pump::{self, LoadingRequest},
    match_diagnostics::{FileReplay, ReplayBar, ReplayButton, Transport},
    match_runtime::{frame_pacer, sim_tick_driver},
};
use crate::ui::game_screen::GameScreen;
use anyhow::{ensure, Result};
use std::time::Instant;
use winit::keyboard::KeyCode;

pub(crate) fn install(state: &mut AppState, request: &ReplayLaunchRequest) {
    if !request.arena || request.live.is_some() || request.capture_output.is_some() {
        return;
    }
    let mut bar = Transport::default();
    bar.total = request.replay.ticks.last().map_or(0, |t| t.tick) as usize;
    bar.rate = (request.replay.header.tick_hz as usize).max(1);
    // Arena's command log is immutable. Mark clusters of actual attack orders,
    // keeping a minimum spacing on long matches. These are navigation cues,
    // never additional simulation inputs.
    use crate::sim::command::Command;
    let span=(bar.rate * 12).max(bar.total / 48);
    let mut count=0;
    let mut window=0;
    for t in &request.replay.ticks {
        let tick=t.tick as usize;
        if tick >= window+bar.rate*3 {
            count=0;
            window=tick;
        }
        for c in &t.commands {
            match &c.payload {
                Command::Attack{..} | Command::ForceAttackCell{..} => count+=1,
                Command::LaunchSuperWeapon{..} => count+=4,
                _=>{}
            }
        }
        if count>=4 && bar.battles.last().is_none_or(|&prev| tick>prev+span) {
            bar.battles.push(tick);
            count=0;
        }
    }
    if std::env::var_os("SUPERAI_VIEWER_TRACE").is_some() {
        eprintln!("timeline markers={:?}",bar.battles);
    }
    state.match_state.match_diagnostics.timeline = Some(FileReplay {
        reconstructing:false, index:None,
        last:None,credit:0.,pan:None,wheel:0.,
        bar,
        source: request.replay.clone(),
        map: request.map_beside.clone(),
        colors: request.display_colors.clone(),
        digest: request.replay_sha256.clone(),
        restore: None,
        trace: std::env::var_os("SUPERAI_VIEWER_TRACE").is_some(),
    });
}

fn reanchor(state: &mut AppState) {
    state.platform.frame_pacer.reanchor(frame_pacer::wall_clock_ms());
    state.platform.window.request_redraw();
}

pub(crate) fn key(state: &mut AppState, code: KeyCode, repeat: bool) -> bool {
    let Some(f) = &mut state.match_state.match_diagnostics.timeline else { return false };
    if code==KeyCode::Escape && (f.bar.target.is_some() || f.bar.time(0).dragging) {
        f.bar.target=None;
        f.bar.progress=None;
        f.bar.cancel_drag();
        f.reconstructing=false;
        if let Some(i)=&mut f.index {let _=i.request(None);}
        if f.trace {eprintln!("timeline cancelled");}
        reanchor(state);
        return true;
    }
    let action = match code {
        KeyCode::Space => ReplayButton::PlayPause,
        KeyCode::PageUp => ReplayButton::Back,
        KeyCode::PageDown => ReplayButton::Forward,
        KeyCode::KeyS => ReplayButton::Fast,
        KeyCode::KeyJ => ReplayButton::BackTen,
        KeyCode::KeyL => ReplayButton::ForwardTen,
        KeyCode::KeyM => ReplayButton::Mark,
        KeyCode::BracketLeft => ReplayButton::PrevMark,
        KeyCode::BracketRight => ReplayButton::NextMark,
        KeyCode::Digit0 => ReplayButton::Start,
        KeyCode::Digit1 => ReplayButton::Seek(f.bar.total/10),
        KeyCode::Digit2 => ReplayButton::Seek(f.bar.total*2/10),
        KeyCode::Digit3 => ReplayButton::Seek(f.bar.total*3/10),
        KeyCode::Digit4 => ReplayButton::Seek(f.bar.total*4/10),
        KeyCode::Digit5 => ReplayButton::Seek(f.bar.total/2),
        KeyCode::Digit6 => ReplayButton::Seek(f.bar.total*6/10),
        KeyCode::Digit7 => ReplayButton::Seek(f.bar.total*7/10),
        KeyCode::Digit8 => ReplayButton::Seek(f.bar.total*8/10),
        KeyCode::Digit9 => ReplayButton::Seek(f.bar.total*9/10),
        KeyCode::Home => ReplayButton::Start,
        KeyCode::End => ReplayButton::End,
        KeyCode::Comma => ReplayButton::Previous,
        KeyCode::Period => ReplayButton::Next,
        _ => return false,
    };
    if !repeat {
        let tick = state.match_state.sim_runtime.committed_tick();
        f.bar.button(tick, action);
        f.last=None;
        if f.trace {
            let input=&state.match_state.input;
            eprintln!("timeline key={code:?} tick={tick} paused={} speed={} marks={} camera={} {}", f.bar.time(tick).paused,f.bar.speed(),f.bar.marks.len(),input.camera_x(),input.camera_y());
        }
        reanchor(state);
    }
    true
}

pub(crate) fn pointer(state: &mut AppState, edge: Option<bool>) -> bool {
    let Some(f) = &mut state.match_state.match_diagnostics.timeline else { return false };
    let Some(bar) = ReplayBar::new(
        crate::app::input::camera::tactical_viewport_px(
            &state.platform, &state.renderer, state.frontend.chrome.screen(),
            state.match_state.match_presentation.sidebar_layout_spec(), &state.settings,
        ),
        state.renderer.bit_font.cell_height() as i32,
    ) else {
        f.bar.cancel_drag();
        return false;
    };
    let tick = state.match_state.sim_runtime.committed_tick();
    let pos = state.match_state.input.cursor_position();
    if f.pan.is_some() {
        // Native tactical camera polls the fixed press anchor, including when
        // the cursor stops moving. Don't leak the held gesture into the bar.
        f.bar.hover=None;
        return true;
    }
    let hover=f.bar.hover;
    let consumed = f.bar.pointer(bar, tick, pos, edge);
    if edge.is_some() && consumed { f.last=None; }
    if f.trace && edge.is_some() {
        eprintln!("timeline pointer={pos:?} edge={edge:?} rect={},{},{},{} consumed={consumed}",
                  bar.left, bar.top, bar.width, bar.height);
    }
    if consumed || hover!=f.bar.hover {
        state.platform.window.request_redraw();
    }
    consumed
}

fn area(state:&AppState)->(bool,bool){
    let viewport=crate::app::input::camera::tactical_viewport_px(
        &state.platform,&state.renderer,state.frontend.chrome.screen(),
        state.match_state.match_presentation.sidebar_layout_spec(),&state.settings);
    let (x,y,w,h)=viewport;
    let pos=state.match_state.input.cursor_position();
    let inside=(x as f32..(x+w) as f32).contains(&pos.0)
        && (y as f32..(y+h) as f32).contains(&pos.1);
    let bar=ReplayBar::new(viewport,state.renderer.bit_font.cell_height() as i32);
    (inside,bar.is_some_and(|b| (b.left..b.left+b.width).contains(&(pos.0 as i32))
        && (b.top..b.top+b.height).contains(&(pos.1 as i32))))
}

pub(crate) fn middle(state:&mut AppState, press:bool)->bool {
    use winit::event::MouseButton;
    let (inside,on_bar)=area(state);
    let Some(f)=&mut state.match_state.match_diagnostics.timeline else {return false};
    let input=&mut state.match_state.input;
    if press {
        if !inside || on_bar || f.bar.time(0).dragging || f.pan.is_some()
            || input.tactical_mouse().right_held() || !input.tactical_mouse().press_may_arm() {
            return false;
        }
        f.pan=Some(input.cursor_position());
    } else if f.pan.take().is_none() {return false;}
    // Use the game's actual ScrollMethod 0 controller, including its dead
    // zone, user scroll rate, edge boost, zoom and independent radar clock.
    crate::app::match_runtime::watching::mouse_parts(
        input,false,true,MouseButton::Right,press);
    if f.trace {eprintln!("timeline middle={press} camera={} {}",input.camera_x(),input.camera_y());}
    state.platform.window.request_redraw();
    true
}

pub(crate) fn wheel(state:&mut AppState, dx:f32, dy:f32)->bool {
    let (inside,on_bar)=area(state);
    if !inside || !dx.is_finite() || !dy.is_finite() {return false;}
    let Some(f)=&mut state.match_state.match_diagnostics.timeline else {return false};
    let modifiers=state.platform.modifiers.live();
    let input=&mut state.match_state.input;
    let (dx,dy)=(dx.clamp(-5.,5.),dy.clamp(-5.,5.));
    if on_bar {
        if f.bar.time(0).dragging {return true;}
        f.wheel=(f.wheel+dy).clamp(-5.,5.);
        let tick=state.match_state.sim_runtime.committed_tick();
        while f.wheel.abs()>=1. {
            f.bar.button(tick,if f.wheel>0. {ReplayButton::ForwardTen} else {ReplayButton::BackTen});
            f.wheel-=f.wheel.signum();
        }
    } else if modifiers.control_key() {
        crate::app::input::camera::wheel_zoom(input,dy);
    } else {
        let (x,y)=if modifiers.shift_key() {(-dy-dx,0.)} else {(-dx,-dy)};
        let scale=state.renderer.frame_scale(state.frontend.chrome.screen());
        crate::app::input::camera::pan_window_pixels(input,scale,x*84.,y*84.);
    }
    if f.trace {eprintln!("timeline wheel bar={on_bar} camera={} {}",input.camera_x(),input.camera_y());}
    state.platform.window.request_redraw();
    true
}

// Keep input and loading responsive, but never present a reconstruction
// tick. A new click can replace the target between bounded batches.
pub(crate) fn hidden(state:&AppState)->bool {
    *state.frontend.chrome.screen()==GameScreen::InGame
        && !state.match_state.sim_runtime.is_lent()
        && state.match_state.match_diagnostics.timeline.as_ref()
            .is_some_and(|f| f.index.is_none() && f.reconstructing && f.bar.target.is_some() && !f.bar.time(0).dragging)
}

pub(crate) fn pump(state: &mut AppState) {
    if *state.frontend.chrome.screen() != GameScreen::InGame
        || state.match_state.sim_runtime.is_lent()
        || !state.match_state.match_diagnostics.timeline.as_ref().is_some_and(|f| {
            (f.bar.target.is_some() || (f.bar.speed()>1 && !f.bar.blocked()
             && !f.bar.time(state.match_state.sim_runtime.committed_tick()).paused)) && !f.bar.time(0).dragging
        })
    {
        return;
    }
    // Only this bounded batch bypasses the presentation pause. The recorded
    // replay cursor, admission checks, and game-input lock stay installed.
    let Some(mut file) = state.match_state.match_diagnostics.timeline.take() else { return };
    let seeking=file.bar.target.is_some();
    let result=if seeking {
        if !file.reconstructing && file.trace {
            eprintln!("timeline skip from={} to={} speed={}",state.match_state.sim_runtime.committed_tick(),
                file.bar.target.unwrap(),file.bar.speed());
        }
        file.reconstructing=true;
        file.last=None;
        file.credit=0.;
        if file.index.is_some() {
            match jump(state,&mut file) {
                Ok(()) => Ok(()),
                Err(e) => {
                    log::warn!("Using inline replay reconstruction: {e:#}");
                    if file.trace { eprintln!("timeline fallback: {e:#}"); }
                    file.index=None;
                    step(state,&mut file)
                }
            }
        } else { step(state,&mut file) }
    } else {
        accelerated(state,&mut file)
    };
    if let Err(error) = result {
        log::error!("Replay seek cancelled: {error:#}");
        if file.trace {
            eprintln!("timeline failed: {error:#}");
        }
        file.bar.fail(error.to_string());
    }
    file.reconstructing=file.bar.target.is_some();
    state.match_state.match_diagnostics.timeline = Some(file);
    if seeking && !hidden(state) {reanchor(state);}
}

// Only a hash-matched world and its synchronized replay cursor may replace
// the current frame. Until both arrive, draw the old world and live controls.
fn jump(state:&mut AppState, file:&mut FileReplay)->Result<()> {
    let target=file.bar.target.unwrap() as u64;
    let index=file.index.as_mut().unwrap();
    let Some(point)=index.request(Some(target))? else {
        file.bar.progress=Some(index.progress() as usize);
        return Ok(());
    };
    let hash=point.world.simulation.state_hash();
    let loaded=Loaded {replay:file.source.clone(), map_beside:file.map.clone()};
    ensure!(point.world.simulation.session().tick()==target && hash==loaded.hash(target)?,
            "index state differs at {target}");
    let m=&mut state.match_state;
    let cursor=m.match_diagnostics.playback_and_observations_mut().0
        .ok_or_else(||anyhow::anyhow!("no playback cursor"))?;
    let (world,_)=m.sim_runtime.tick_parts().ok_or_else(||anyhow::anyhow!("no playback world"))?;
    world.simulation=point.world.simulation;
    *cursor=point.cursor;
    file.bar.target=None;
    file.bar.progress=None;
    if file.trace {
        eprintln!("timeline arrived={target} hash={hash:016x} paused={} indexed=true",file.bar.time(target).paused);
    }
    Ok(())
}

// Wall-clock playback. Submit only original, hash-checked Arena frames. Limit
// work per window pass, discarding excess lag instead of freezing the camera.
fn accelerated(state:&mut AppState, file:&mut FileReplay)->Result<()> {
    let now=Instant::now();
    let elapsed=file.last.replace(now).map_or(0., |last| now.duration_since(last).as_secs_f64());
    let speed=file.bar.speed();
    let per_second=(file.bar.rate*speed) as f64;
    file.credit=(file.credit+elapsed*per_second).min((per_second*0.1).max(24.));
    while file.credit>=1. && state.match_state.match_diagnostics.playback_can_advance() {
        let old=simulation(state)?.session().tick();
        sim_tick_driver::advance_arena_frame(state);
        check_replay(state)?;
        let frame=simulation(state)?.session().tick();
        file.credit-=1.;
        if frame==file.bar.total as u64 && state.match_state.match_diagnostics.playback_can_advance() {
            sim_tick_driver::advance_arena_frame(state);
            check_replay(state)?;
        }
        ensure!(frame>old || !state.match_state.match_diagnostics.playback_can_advance(), "playback stalled");
        if now.elapsed().as_millis()>=if speed>=16 {14} else {10} {break;}
    }
    Ok(())
}

fn step(state: &mut AppState, file: &mut FileReplay) -> Result<()> {
    let Some(target) = file.bar.target.map(|x| x as u64) else { return Ok(()) };
    check_replay(state)?;
    if let Some((x, y, zoom, aim, owner)) = file.restore.take() {
        if let Some(owner) = owner {
            let id = simulation(state)?.interner().get(&owner);
            crate::app::input_driver::set_arena_view(
                &state.platform, &mut state.match_state, &mut state.audio.sfx_player, id,
            );
        }
        let input = &mut state.match_state.input;
        input.set_camera_position(x, y);
        input.set_zoom_level(zoom);
        input.set_zoom_target(aim);
    }
    let loaded = Loaded { replay: file.source.clone(), map_beside: file.map.clone() };
    let now = simulation(state)?.session().tick();
    if target < now {
        let request = LoadingRequest::replay(
            loaded.replay.standalone_startup()?, loaded.map_beside.as_deref(), &file.colors,
        )?;
        let sim = simulation(state)?;
        let owner = state.match_state.sim_runtime.replay_view().flatten()
            .map(|id| sim.interner().resolve(id).to_owned());
        let input = &state.match_state.input;
        file.restore = Some((input.camera_x(), input.camera_y(), input.zoom_level(), input.zoom_target(), owner));
        state.external_launch.clear_replay_error();
        let diag = &mut state.match_state.match_diagnostics;
        diag.begin_playback(loaded.replay, None, file.digest.clone());
        diag.configure_arena(true, None);
        pump::begin_loading(state, request);
        return Ok(());
    }
    let start = Instant::now();
    loop {
        let before = simulation(state)?.session().tick();
        let can_step = state.match_state.match_diagnostics.playback_can_advance();
        if before == target && (target != loaded.end() || !can_step) {
            let hash = simulation(state)?.state_hash();
            ensure!(loaded.hash(target)? == hash, "state hash differs at {target}");
            file.bar.target = None;
            if file.trace {
                eprintln!("timeline arrived={target} hash={hash:016x} paused={}", file.bar.time(target).paused);
            }
            return Ok(());
        }
        ensure!(can_step && before <= target, "replay stopped before frame {target}");
        sim_tick_driver::advance_arena_frame(state);
        check_replay(state)?;
        ensure!(simulation(state)?.session().tick() > before
                || !state.match_state.match_diagnostics.playback_can_advance(),
                "replay made no progress at frame {before}");
        // Check for new input without presenting intermediate frames.
        if start.elapsed().as_millis() >= 12 {
            return Ok(());
        }
    }
}
