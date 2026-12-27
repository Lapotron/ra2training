    // Use exactly the same battlefield viewport, pixel font, and camera
    // translation as the pointer code and the game's message overlay.
    if *state.frontend.screen == GameScreen::InGame
        && let Some(file) = &state.match_state.match_diagnostics.timeline
        && let Some(bar) = crate::app::match_diagnostics::ReplayBar::new(
            crate::app::input::camera::tactical_viewport_px(
                state.platform, state.renderer, state.frontend.screen,
                state.match_state.match_presentation.sidebar_layout_spec(), state.settings,
            ),
            state.renderer.bit_font.cell_height() as i32,
        )
    {
        let time = file.bar.time(state.match_state.sim_runtime.committed_tick());
        let mut players = Vec::new();
        if let Some(runtime) = state.match_state.sim_runtime.presentation() {
            let sources = crate::app::match_protocol::house_ui::HouseUiSources::new(
                state.match_state.match_presentation.house_color_map(),
                state.match_state.sim_runtime.rules(), state.strings.table(), "Computer",
            );
            let sim = &runtime.simulation;
            for house in sim.houses().in_order() {
                let id = house.name();
                if !house.multiplay_passive() && !sim.session().is_observer_house(id) {
                    players.push((sources.ui_name(sim, id, None, |_| None), sources.text_rgb(sim, id)));
                }
            }
        }
        let names = players.iter().map(|(s, c)| (s.as_str(), *c)).collect::<Vec<_>>();
        replay_hud::draw(
            bar, time, &state.renderer.bit_font,
            [state.match_state.input.camera_x(), state.match_state.input.camera_y()],
            &names, &mut message_fill, &mut message_text, &file.bar,
        );
    }
