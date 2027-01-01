from engine import *

@st.fragment
def render_details_button(row):
    if st.button("Details", key=f"details_{row['id']}", width='stretch'):
        show_game_detail(row)

@st.dialog("Game details")
def show_game_detail(row):
    st.markdown(f"**{row['Game']}**")
    if pd.notna(row.get('Stage')):
        st.caption(row['Stage'])
    score_val = row.get('Score_Compact', row.get('Score'))
    if pd.notna(score_val):
        st.write(score_val)

    st.divider()
    st.markdown("**Win probability**")
    if bool(row.get('serve_ambiguous')) and pd.notna(row.get('Home_Win_Pct_low')):
        st.caption("Server unclear — showing range across both scenarios")
        col1, col2 = st.columns(2)
        col1.metric("Away", f"{row['Away_Win_Pct_low'] * 100:.0f}–{row['Away_Win_Pct_high'] * 100:.0f}%")
        col2.metric("Home", f"{row['Home_Win_Pct_low'] * 100:.0f}–{row['Home_Win_Pct_high'] * 100:.0f}%")
    elif pd.notna(row.get('Home Win %')) or pd.notna(row.get('Away Win %')):
        col1, col2 = st.columns(2)
        if pd.notna(row.get('Away Win %')):
            col1.metric("Away", f"{row['Away Win %'] * 100:.0f}%")
        if pd.notna(row.get('Home Win %')):
            col2.metric("Home", f"{row['Home Win %'] * 100:.0f}%")
        if pd.notna(row.get('Draw %')):
            st.metric("Draw", f"{row['Draw %'] * 100:.0f}%")
        if pd.notna(row.get('Home Win Pre %')):
            st.caption(f"Pre-game home win: {row['Home Win Pre %'] * 100:.0f}%")
    elif pd.notna(row.get('Home Win Pre %')) or pd.notna(row.get('Away Win Pre %')):
        col1, col2 = st.columns(2)
        if pd.notna(row.get('Away Win Pre %')):
            col1.metric("Away (pre-game)", f"{row['Away Win Pre %'] * 100:.0f}%")
        if pd.notna(row.get('Home Win Pre %')):
            col2.metric("Home (pre-game)", f"{row['Home Win Pre %'] * 100:.0f}%")
    else:
        st.caption("No win probability data available.")

    st.divider()
    st.markdown("**Excitement index breakdown**")
    progress_str = str(row.get('Progress', ''))
    is_delayed = bool(re.search(r'Delayed|Delay|Rain Delay|Interrupted|Suspended', progress_str, re.IGNORECASE))
    start_time = row.get('Start Time (MT)')
    is_pregame = (
                         bool(re.search(r'EST|EDT|Scheduled|Not started', progress_str, re.IGNORECASE)) or
                         (pd.notna(start_time) and start_time > pd.Timestamp.now(tz='US/Mountain'))
                 ) and not is_delayed

    closeness_label = 'Pre-game closeness' if is_pregame else 'Live closeness'
    closeness_val = row.get('Closeness_Score') if is_pregame else row.get('Live_Closeness')
    if bool(row.get('serve_ambiguous')) and pd.notna(row.get('Live_low')):
        st.caption("Server unclear — showing range across both scenarios")
        components = [
            ('Base stakes', row.get('Base_Stakes'), row.get('Base_Stakes'), None),
            ('Quality score', row.get('Quality_Score'), row.get('Quality_Score'), row.get('Quality_Score_Base')),
            ('Live closeness', row.get('Live_Closeness_low'), row.get('Live_Closeness_high'), None),
            ('Late-game bonus', row.get('Late_Game_Bonus_low'), row.get('Late_Game_Bonus_high'), None),
            ('Preference bonus', row.get('Preference_Bonus'), row.get('Preference_Bonus'), row.get('Preference_Bonus_Base')),
        ]
        for label, low, high, base in components:
            if pd.notna(low) and pd.notna(high):
                line = f"{label}: {low:.1f}" if abs(high - low) < 0.05 else f"{label}: {low:.1f}-{high:.1f}"
                if pd.notna(base) and abs(base - low) >= 0.1:
                    line += f" (base: {base:.1f})"
                st.write(line)
    else:
        components = [
            ('Base stakes', row.get('Base_Stakes'), None),
            ('Quality score', row.get('Quality_Score'), row.get('Quality_Score_Base')),
            (closeness_label, closeness_val, None),
            ('Late-game bonus', row.get('Late_Game_Bonus'), None),
            ('Preference bonus', row.get('Preference_Bonus'), row.get('Preference_Bonus_Base')),
        ]
        for label, val, base in components:
            if pd.notna(val):
                line = f"{label}: {val:.1f}"
                if pd.notna(base) and abs(base - val) >= 0.1:
                    line += f" (base: {base:.1f})"
                st.write(line)

def excitement_color(value, vmin=0, vmax=100):
    """Interpolate background color from white (low) to red (high)."""
    t = max(0, min(1, (value - vmin) / (vmax - vmin)))
    r1, g1, b1 = 255, 255, 255   # white
    r2, g2, b2 = 200, 40, 40     # red
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return r, g, b

def text_color_for_bg(r, g, b):
    """Pick dark or light text based on background luminance."""
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return '#1a1a1a' if luminance > 0.6 else '#ffffff'

def get_finished_score_display(row):
    away_score, home_score = row.get('Away Score'), row.get('Home Score')
    tennis_str = row.get('tennis_score_string')
    set_summary = row.get('set_summary') # volleyball per-set scores

    if pd.isna(away_score) or pd.isna(home_score):
        return row.get('Score_Compact')  # fallback for postponed/abnormal statuses

    if row.get('home_winner') == True:
        result = f"{int(home_score)}-{int(away_score)}"
        if pd.notna(tennis_str) and tennis_str != '':
            flipped_sets = re.sub(r'(\d+)-(\d+)', lambda m: f"{m.group(2)}-{m.group(1)}", tennis_str)
            result += f" ({flipped_sets})"
        elif pd.notna(set_summary) and set_summary != '':
            flipped_sets = re.sub(r'(\d+)-(\d+)', lambda m: f"{m.group(2)}-{m.group(1)}", set_summary)
            result += f" ({flipped_sets})"
    else:
        result = f"{int(away_score)}-{int(home_score)}"
        if pd.notna(tennis_str) and tennis_str != '':
            result += f" ({tennis_str})"
        elif pd.notna(set_summary) and set_summary != '':
            result += f" ({set_summary})"

    extra = re.search(r'Final/(\w+)', str(row.get('Progress', '')))
    if extra:
        result += f" ({extra.group(1)})"

    return result

def render_game_card(row, index_col='Live', show_score=True,
                     use_start_time_label=False, is_live=False, show_details=True):
    idx_val = row.get(index_col)

    if is_live:
        border_color = '#c82828'
        border_width = '2px'
    else:
        border_color = 'rgba(128,128,128,0.4)'
        border_width = '1px'

    if use_start_time_label:
        start_time = row.get('Start Time (MT)')
        progress = start_time.tz_convert(USER_TZ).strftime('%I:%M %p').lstrip('0') if pd.notna(start_time) else ''
    else:
        progress = row.get('Progress', '')
        if pd.notna(progress) and 'Tennis' in str(row.get('Sport', '')):
            if re.match(r'^\d+(st|nd|rd|th)$', str(progress).strip()):
                progress = f"{progress} Set"

    if is_live:
        live_badge = ("<span style='display:inline-flex;align-items:center;gap:4px;'>"
                      "<span style='width:6px;height:6px;border-radius:50%;background:#c82828;"
                      "display:inline-block;'></span><span>Live</span></span>")
        top_right_html = f"{live_badge} · {progress}" if progress else live_badge
    else:
        top_right_html = progress

    top_left_text = f"{row['Sport']} · {row['League']}"
    if pd.notna(row.get('Stage')):
        top_left_text += f" · {row['Stage']}"

    broadcast_label = row.get('Broadcast_Display') if pd.notna(row.get('Broadcast_Display')) else row.get('Broadcast')
    broadcast_html = (f"<span style='font-size:12px;background:rgba(59,130,246,0.18);color:#3b82f6;"
                      f"padding:3px 8px;border-radius:6px;display:inline-block;font-weight:500;'>{broadcast_label}</span>"
                      if pd.notna(broadcast_label) else '')
    score_html = (f"<div style='font-size:17px;font-weight:500;color:var(--text-color);margin-top:4px;'>{row['Score_Compact']}</div>"
                  if show_score and pd.notna(row.get('Score_Compact')) else '')

    index_html = ''
    is_ambiguous = (
            bool(row.get('serve_ambiguous')) and
            pd.notna(row.get('Live_low')) and pd.notna(row.get('Live_high'))
    )

    if is_ambiguous:
        low, high = row['Live_low'], row['Live_high']
        r, g, b = excitement_color((low + high) / 2)  # color by midpoint
        txt_color = text_color_for_bg(r, g, b)
        index_html = (f"<span title='Server unclear \u2014 range across both scenarios' "
                      f"style='background:rgb({r},{g},{b});color:{txt_color};"
                      f"font-size:20px;font-weight:700;padding:4px 12px;border-radius:8px;"
                      f"display:inline-block;'>{low:.0f}\u2013{high:.0f}</span>")
    elif pd.notna(idx_val):
        r, g, b = excitement_color(idx_val)
        txt_color = text_color_for_bg(r, g, b)
        index_html = (f"<span style='background:rgb({r},{g},{b});color:{txt_color};"
                      f"font-size:22px;font-weight:700;padding:4px 14px;border-radius:8px;"
                      f"display:inline-block;'>{idx_val:.0f}</span>")

    card_html = (
        f"<div style='border:{border_width} solid {border_color};border-radius:12px;padding:14px 18px 18px;margin-bottom:12px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;width:100%;'>"
        f"<span style='font-size:13px;color:var(--text-color);opacity:0.6;'>{top_left_text}</span>"
        f"<span style='font-size:12px;color:var(--text-color);opacity:0.6;text-align:right;'>{top_right_html}</span>"
        f"</div>"
        f"<div style='font-weight:600;font-size:15px;color:var(--text-color);margin-top:6px;'>{row['Game']}</div>"
        f"{score_html}"
        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-top:10px;margin-bottom:6px;'>"
        f"<span>{broadcast_html}</span>"
        f"<span style='margin-top:-4px;'>{index_html}</span>"
        f"</div>"
        f"</div>"
    )

    st.markdown(card_html, unsafe_allow_html=True)

    if show_details:
        render_details_button(row)


def render_card_grid(df, index_col='Live', n_cols=3, show_score=True,
                     use_start_time_label=False, is_live=False, show_details=True):
    rows = list(df.iterrows())
    for row_start in range(0, len(rows), n_cols):
        row_chunk = rows[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, (_, row) in zip(cols, row_chunk):
            with col:
                render_game_card(row, index_col=index_col, show_score=show_score,
                                 use_start_time_label=use_start_time_label, is_live=is_live,
                                 show_details=show_details)

def render_finished_card(row):
    game_val = row['Game'] if pd.notna(row['Game']) else f"{row.get('Away', '')} @ {row.get('Home', '')}"
    away_name, home_name = game_val.split(' @ ', 1) if ' @ ' in game_val else (game_val, '')

    if row.get('away_winner') == True:
        game_html = (f"<span style='font-weight:600;color:var(--text-color);'>{away_name}</span> "
                    f"<span style='opacity:0.5;font-size:12px;'>defeated</span> "
                    f"<span style='opacity:0.55;color:var(--text-color);'>{home_name}</span>")
    elif row.get('home_winner') == True:
        game_html = (f"<span style='font-weight:600;color:var(--text-color);'>{home_name}</span> "
                    f"<span style='opacity:0.5;font-size:12px;'>defeated</span> "
                    f"<span style='opacity:0.55;color:var(--text-color);'>{away_name}</span>")
    else:
        game_html = f"<span style='color:var(--text-color);'>{away_name}</span> <span style='opacity:0.5;'>vs</span> <span style='color:var(--text-color);'>{home_name}</span>"

    score_text = get_finished_score_display(row)
    score_html = (
        f"<div style='font-size:15px;font-weight:500;color:var(--text-color);margin-top:4px;'>{score_text}</div>"
        if pd.notna(score_text) else '')

    stage = row.get('Stage')
    is_tennis = 'ATP' in str(row.get('League', '')) or 'WTA' in str(row.get('League', ''))
    show_stage = (pd.notna(stage) and str(stage).strip() != '' and not is_tennis
                  and not re.search(r'regular season|preseason', str(stage), re.I))
    stage_html = (f"<div style='font-size:12px;color:var(--text-color);opacity:0.6;margin-top:2px;'>{stage}</div>"
                  if show_stage else '')

    start_time = row.get('Start Time (MT)')
    time_str = start_time.tz_convert(USER_TZ).strftime('%I:%M %p').lstrip('0') if pd.notna(start_time) else ''

    card_html = (
        f"<div style='border:1px solid rgba(128,128,128,0.25);border-radius:12px;padding:10px 16px;margin-bottom:10px;opacity:0.7;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;width:100%;'>"
        f"<span style='font-size:12px;color:var(--text-color);opacity:0.6;'>{time_str}</span>"
        f"<span style='font-size:11px;color:var(--text-color);opacity:0.5;text-transform:uppercase;letter-spacing:0.03em;'>Final</span>"
        f"</div>"
        f"<div style='font-size:14px;margin-top:4px;'>{game_html}</div>"
        f"{score_html}"
        f"{stage_html}"
        f"</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_finished_card_grid(df, n_cols=4):
    rows = list(df.iterrows())
    for row_start in range(0, len(rows), n_cols):
        row_chunk = rows[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, (_, row) in zip(cols, row_chunk):
            with col:
                render_finished_card(row)

def render_upcoming_sort_control(state_key):
    """Render a Start Time / Excitement Index sort radio and return (sort_cols, sort_ascending)."""
    mode = st.radio("Sort by", ('Start Time', 'Excitement Index'),
                     index=('Start Time', 'Excitement Index').index(st.session_state[state_key]),
                     horizontal=True, key=f'{state_key}_radio')
    st.session_state[state_key] = mode
    if mode == 'Excitement Index':
        return ['Total', 'Start Time (MT)'], [False, True]
    return ['Start Time (MT)', 'Total'], [True, False]

#======================================================================================================================#
#  MAIN EXECUTION AND UI
#======================================================================================================================#
st.set_page_config(page_title='Unified Sports Dashboard', layout='wide')
st.title('Unified Sports Dashboard')
USER_TZ = st.context.timezone or 'US/Mountain'

if 'filter_nonnational' not in st.session_state: st.session_state['filter_nonnational'] = False
if 'filter_unavailable' not in st.session_state: st.session_state['filter_unavailable'] = False
if 'soon_sort_mode' not in st.session_state: st.session_state['soon_sort_mode'] = 'Start Time'
if 'later_sort_mode' not in st.session_state: st.session_state['later_sort_mode'] = 'Start Time'

if 'day_selector' not in st.session_state:
    now_mt = datetime.now(pytz.timezone('US/Mountain'))
    st.session_state['day_selector'] = 'Yesterday' if now_mt.hour < 9 else 'Today'

DAYS = ['Yesterday', 'Today', 'Tomorrow']

def step_day(delta):
    current = st.session_state.get('day_selector', 'Today')
    idx = DAYS.index(current)
    st.session_state['day_selector'] = DAYS[max(0, min(2, idx + delta))]

idx = DAYS.index(st.session_state['day_selector'])
prev_day = DAYS[idx - 1] if idx > 0 else None
next_day = DAYS[idx + 1] if idx < len(DAYS) - 1 else None

col_l, col_mid, col_r = st.columns([1, 2, 1])
with col_l:
    if prev_day:
        st.button(f'⬅️ {prev_day}', on_click=step_day, args=(-1,), width='stretch')
with col_mid:
    st.markdown(f"<h3 style='text-align:center;'>{st.session_state['day_selector']}</h3>", unsafe_allow_html=True)
with col_r:
    if next_day:
        st.button(f'{next_day} ➡️', on_click=step_day, args=(1,), width='stretch')

st.caption(f"Times shown in {USER_TZ}")

st.divider()
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    filter_unavailable = st.checkbox('🚫 Show Only Accessible Games', value=st.session_state.get('filter_unavailable'))
    st.session_state['filter_unavailable'] = filter_unavailable
    filter_nonnational = st.checkbox('🎥 Show Only National Games', value=st.session_state.get('filter_nonnational'))
    st.session_state['filter_nonnational'] = filter_nonnational
with col2:
    if st.button('🔄 Refresh Game Data'):
        fetch_espn_events.clear()
        st.rerun()
    if st.button('⚠️ Rebuild Daily Baseline'):
        # Clean the odds API cache just in case the nulls are stuck there
        fetch_odds_api.clear()
        fetch_active_tennis_keys.clear()
        # Set a flag to trigger the rebuild on the next rerun
        st.session_state['force_rebuild'] = True
        st.rerun()

selected_day = st.session_state['day_selector']
odds_refresh_targets = []
if selected_day == 'Today':
    # Catch the rebuild flag (defaults to False, resets to False after popping)
    force_rebuild = st.session_state.pop('force_rebuild', False)

    # Process today's games/matches
    all_df = pd.DataFrame()
    remaining, used = [], []
    all_missing_odds = []

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_one_league, sport, league, force_rebuild): (sport, league)
            for sport, league in SPORT_LEAGUES
        }
        for future in as_completed(futures):
            sport, league = futures[future]
            try:
                result = future.result()
            except Exception as e:
                import traceback
                st.warning(f"Failed to process {sport} ({league}): {e}")
                st.code(traceback.format_exc())
                continue
            if result is None:
                continue
            live_sp_df, usage, missing_odds, needs_live_odds = result
            if needs_live_odds:
                odds_refresh_targets.append((sport, league))
            all_missing_odds.extend(missing_odds)
            all_df = live_sp_df.copy() if all_df.empty else pd.concat([all_df, live_sp_df])
            if usage:
                remaining.append(usage[0])
                used.append(usage[1])
    if all_missing_odds:
        with st.expander(f"⚠️ Missing pre-event odds for {len(all_missing_odds)} game(s)"):
            lines = []
            for game, hint in all_missing_odds:
                lines.append(f"- {game}")
                if pd.notna(hint) and hint:
                    lines.append(f"    - {hint}")
            st.warning("\n".join(lines))

    # ------------------------------------------
    # Filter and categorize view
    # ------------------------------------------
    with col2:
        if st.button('🔄 Refresh Odds', disabled=not odds_refresh_targets,
                     help='Re-fetch odds for live games with no real-time win probability'):
            for sport_to_refresh, league_to_refresh in odds_refresh_targets:
                fetch_odds_api.clear(sport_to_refresh, league_to_refresh)
            st.rerun()

    if not all_df.empty:
        all_df = all_df.reset_index(drop=True)

        available_leagues = sorted(all_df['League'].dropna().unique().tolist())

        if 'leagues_filter_stored' not in st.session_state:
            st.session_state['leagues_filter_stored'] = available_leagues

        # Reconcile against what's actually present right now, so a stale entry
        # never gets passed as an invalid default
        stored_selection = [lg for lg in st.session_state['leagues_filter_stored'] if lg in available_leagues]

        with col3:
            selected_leagues = st.multiselect("Filter by League",
                                              options=available_leagues,
                                              default=stored_selection)

            excitement_cutoff = st.number_input("Minimum Excitement Index",
                                                min_value=0, max_value=150, value=0, step=5)

        st.session_state['leagues_filter_stored'] = selected_leagues

        # Apply global filters - but exempt completed games, which should always display
        is_final_pre = all_df['Progress'].str.contains(r'\b(?:final|ended|retired|postponed|canceled|walkover|FT)\b',
                                                       case=False, na=False)

        if st.session_state['filter_unavailable']:
            all_df = all_df[is_final_pre | (all_df['is_accessible'] & all_df['Broadcast'].notna())]
        if st.session_state['filter_nonnational']:
            all_df = all_df[is_final_pre | (all_df['is_national'] & all_df['Broadcast'].notna())]

        all_df = all_df[all_df['League'].isin(selected_leagues)]

        # Tennis next day filtering
        tennis_next_filter = (
                (all_df['Sport'].str.contains('Tennis')) &
                (all_df['Start Time (MT)'].dt.hour == 22) &
                (all_df['Start Time (MT)'].dt.minute == 0)
        )

        all_df = all_df[~tennis_next_filter]

        # Time boundaries and status filters
        now = pd.Timestamp.now(tz='US/Mountain')
        one_hour_later = now + pd.Timedelta(hours=1)

        is_final, is_delayed, is_unstarted, is_live = progress_masks(all_df, now)

        all_df_live = all_df.loc[is_live & ((all_df['Live'] >= excitement_cutoff) | all_df['Live'].isna())].sort_values(
            'Live', ascending=False)
        all_df_delayed = all_df.loc[is_delayed].sort_values('Total', ascending=False)
        all_df_final = all_df.loc[is_final].sort_values('Start Time (MT)', ascending=False)

        future_games = all_df.loc[is_unstarted]
        all_df_soon_raw = future_games.loc[future_games['Start Time (MT)'] <= one_hour_later]
        all_df_later_raw = future_games.loc[future_games['Start Time (MT)'] > one_hour_later]

        # Set colormap
        colors = ['dimgray', 'darkgreen']
        gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

        if not all_df_live.empty:
            st.subheader('🔴 Live Now')
            render_card_grid(all_df_live, index_col='Live', n_cols=4, is_live=True, show_details=True)

        else:
            st.write('No live games at this time')

        if not all_df_delayed.empty:
            st.subheader('⏸️ Weather Delay / Paused')
            render_card_grid(all_df_delayed, index_col='Total', n_cols=4, show_details=True)

        if not all_df_soon_raw.empty:
            st.subheader('⏳ Starting in the next hour')
            sort_cols, sort_asc = render_upcoming_sort_control('soon_sort_mode')
            all_df_soon = all_df_soon_raw.sort_values(sort_cols, ascending=sort_asc)
            render_card_grid(all_df_soon, index_col='Total', n_cols=3, show_score=False,
                             use_start_time_label=True, show_details=True)

        if not all_df_later_raw.empty:
            st.subheader('📅 Later Today')
            sort_cols, sort_asc = render_upcoming_sort_control('later_sort_mode')
            all_df_later = all_df_later_raw.sort_values(sort_cols, ascending=sort_asc)
            render_card_grid(all_df_later, index_col='Total', n_cols=3, show_score=False,
                             use_start_time_label=True, show_details=True)

        if not all_df_final.empty:
            st.subheader('✅ Finished')
            finished_leagues = (all_df_final['League'].dropna().unique().tolist())
            finished_leagues.sort()

            for lg in finished_leagues:
                lg_df = all_df_final[all_df_final['League'] == lg].copy()

                if lg_df.empty:
                    continue

                if 'ATP' in lg or 'WTA' in lg:
                    finished_tourneys = lg_df['Stage'].unique().tolist()
                    for trny in finished_tourneys:
                        trny_df = lg_df[lg_df['Stage'] == trny].copy()
                        lg_trny = f'{lg}: {trny}'

                        st.markdown(f'### {lg_trny}')
                        trny_df = trny_df.sort_values('Start Time (MT)', ascending=False)
                        render_finished_card_grid(trny_df)
                else:
                    st.markdown(f'### {lg}')
                    lg_df = lg_df.sort_values('Start Time (MT)', ascending=False)
                    render_finished_card_grid(lg_df)

        quota_remain, quota_used = fetch_odds_api_quota()
        if not np.isnan(quota_remain):
            st.caption(f"Odds API Requests Remaining: {quota_remain:.0f} (used: {quota_used:.0f})")

    else:
        st.write('No games scheduled for today (or waiting for baseline to cache)')

elif selected_day == 'Yesterday':
    # Process yesterday's games/matches
    all_df_yesterday = pd.DataFrame()

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_yesterday_league, sport, league): (sport, league)
            for sport, league in SPORT_LEAGUES
        }
        for future in as_completed(futures):
            sport, league = futures[future]
            try:
                result = future.result()
            except Exception as e:
                import traceback
                st.warning(f"Failed to process {sport} ({league}): {e}")
                st.code(traceback.format_exc())
                continue
            if result is None:
                continue
            yest_sp_df = result
            all_df_yesterday = yest_sp_df.copy() if all_df_yesterday.empty else pd.concat([all_df_yesterday, yest_sp_df])

    all_df_yesterday = all_df_yesterday.reset_index(drop=True)

    st.subheader('✅ Finished')
    finished_leagues = (all_df_yesterday['League'].dropna().unique().tolist())
    finished_leagues.sort()

    for lg in finished_leagues:
        lg_df = all_df_yesterday[all_df_yesterday['League'] == lg].copy()

        if lg_df.empty:
            continue

        if 'ATP' in lg or 'WTA' in lg:
            finished_tourneys = lg_df['Stage'].unique().tolist()
            for trny in finished_tourneys:
                trny_df = lg_df[lg_df['Stage'] == trny].copy()
                lg_trny = f'{lg}: {trny}'

                st.markdown(f'### {lg_trny}')
                trny_df = trny_df.sort_values('Start Time (MT)', ascending=True)
                render_finished_card_grid(trny_df)
        else:
            st.markdown(f'### {lg}')
            lg_df = lg_df.sort_values('Start Time (MT)', ascending=True)
            render_finished_card_grid(lg_df)

else: # tomorrow
    # Process tomorrow's games/matches
    all_df_tomorrow = pd.DataFrame()

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_tomorrow_league, sport, league): (sport, league)
            for sport, league in SPORT_LEAGUES
        }
        for future in as_completed(futures):
            sport, league = futures[future]
            try:
                result = future.result()
            except Exception as e:
                import traceback

                st.warning(f"Failed to process {sport} ({league}): {e}")
                st.code(traceback.format_exc())
                continue
            if result is None:
                continue
            tmrw_sp_df = result
            all_df_tomorrow = tmrw_sp_df.copy() if all_df_tomorrow.empty else pd.concat(
                [all_df_tomorrow, tmrw_sp_df])

    all_df_tomorrow = all_df_tomorrow.reset_index(drop=True)

    # Apply TV filters
    if st.session_state['filter_unavailable']:
        all_df_tomorrow = all_df_tomorrow[all_df_tomorrow['is_accessible'] & all_df_tomorrow['Broadcast'].notna()]
    if st.session_state['filter_nonnational']:
        all_df_tomorrow = all_df_tomorrow[all_df_tomorrow['is_national'] & all_df_tomorrow['Broadcast'].notna()]

    st.subheader('📅 Tomorrow')
    tomorrow_leagues = (all_df_tomorrow['League'].dropna().unique().tolist())
    tomorrow_leagues.sort()

    for lg in tomorrow_leagues:
        lg_df = all_df_tomorrow[all_df_tomorrow['League'] == lg].copy()

        if lg_df.empty:
            continue

        if 'ATP' in lg or 'WTA' in lg:
            tomorrow_tourneys = lg_df['Stage'].unique().tolist()
            for trny in tomorrow_tourneys:
                trny_df = lg_df[lg_df['Stage'] == trny].copy()
                lg_trny = f'{lg}: {trny}'

                st.markdown(f'### {lg_trny}')
                trny_df = trny_df.sort_values('Start Time (MT)', ascending=True)
                render_card_grid(trny_df, index_col=None, show_score=False, use_start_time_label=True, show_details=True)
        else:
            st.markdown(f'### {lg}')
            lg_df = lg_df.sort_values('Start Time (MT)', ascending=True)
            render_card_grid(lg_df, index_col=None, show_score=False, use_start_time_label=True, show_details=True)