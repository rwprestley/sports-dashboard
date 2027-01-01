from engine import *
import traceback

def send_push(title, message, priority):
    r = requests.post(
        "https://ntfy.sh/",
        json={
            "topic": st.secrets["ntfy"]["topic"],
            "title": title,
            "message": message,
            "priority": priority,
        },
        timeout=10,
    )
    r.raise_for_status()

STATE_FILE = 'notify_state.json'
GIST_URL = f"https://api.github.com/gists/{st.secrets['github']['gist_id']}"
GIST_HEADERS = {
    'Authorization': f"token {st.secrets['github']['token']}",
    'Accept': 'application/vnd.github.v3+json',
    'User-Agent': 'UnifiedSportsDashboard/1.0'
}

def today_mt():
    return datetime.now(ZoneInfo('US/Mountain')).strftime('%Y-%m-%d')

def load_state():
    """Last run's levels, or empty if there's no file yet or from another day."""
    r = requests.get(GIST_URL, headers=GIST_HEADERS, timeout=10)
    r.raise_for_status()
    files = r.json()['files']
    if STATE_FILE not in files:
        return {}
    state = json.loads(files[STATE_FILE]['content'])
    return state['sent'] if state['date'] == today_mt() else {}

def save_state(sent):
    content = json.dumps({'date': today_mt(), 'sent': sent})
    r = requests.patch(GIST_URL, headers=GIST_HEADERS, timeout=10,
                       json={'files': {STATE_FILE: {'content': content}}})
    r.raise_for_status()

def next_level(score, prev):
    """A game must fall 10 points below a cutoff before it "loses" that level"""
    if score >= 75 or (prev == 2 and score >= 65):
        return 2
    if score >= 50 or (prev >= 1 and score >= 40):
        return 1
    return 0

all_df = pd.DataFrame()
for sport, league in SPORT_LEAGUES:
    try:
        result = process_one_league(sport, league, force_rebuild=False, allow_live_odds=False)
    except Exception as e:
        st.warning(f"Failed to process {sport} ({league}): {e}")
        print(f"Failed to process {sport} ({league}): {e}")
        st.code(traceback.format_exc())
        print(traceback.format_exc())
        continue
    if result is None:
        continue
    live_sp_df, usage, missing_odds, needs_live_odds = result
    all_df = live_sp_df.copy() if all_df.empty else pd.concat([all_df, live_sp_df])

if all_df.empty:
    print("No games")
    raise SystemExit
else:
    all_df = all_df.reset_index(drop=True)

# Tennis next day filtering
tennis_next_filter = (
        (all_df['Sport'].str.contains('Tennis')) &
        (all_df['Start Time (MT)'].dt.hour == 22) &
        (all_df['Start Time (MT)'].dt.minute == 0)
)

all_df = all_df[~tennis_next_filter]

# Time boundaries and status filters
now = pd.Timestamp.now(tz='US/Mountain')
is_final, is_delayed, is_unstarted, is_live = progress_masks(all_df, now)

all_df_live = all_df.loc[is_live]
all_df_live_no_odds = all_df_live.loc[all_df_live['Home Win %'].notna()]
dropped = len(all_df_live) - len(all_df_live_no_odds)
print(dropped)              # dropped because of lack of live odds

# Keep games without excitement indices from breaking the script
no_index = all_df_live_no_odds['Live'].isna()
if no_index.any():
    cols = ['League', 'Game', 'Progress', 'Base_Stakes', 'Quality_Score',
            'Live_Closeness', 'Late_Game_Bonus', 'Preference_Bonus']
    print('Live games with no index:')
    print(all_df_live_no_odds[no_index].reindex(columns=cols).to_string())
all_df_live_no_odds = all_df_live_no_odds[~no_index]

alerts = all_df_live_no_odds.loc[all_df_live_no_odds['Live'].round() >= 50].sort_values('Live', ascending=False)
alerts['excite_cat'] = 'Interested'
alerts.loc[alerts['Live'].round() >= 75, 'excite_cat'] = 'Must-watch'
print(alerts[['League', 'Game', 'Score', 'Progress', 'Live', 'Broadcast_Display', 'excite_cat', 'is_accessible']])

# Compare each live game with the last run
sent = load_state()
new_levels = {}
for _, row in all_df_live_no_odds.iterrows():
    key = f'{row["League"]}_{row["id"]}'
    prev = sent.get(key, 0)
    level = next_level(round(row['Live']), prev)
    if level > prev:
        new_levels[key] = level
    sent[key] = level

# If anything moved up, send one report listing every interesting game
if new_levels:
    lines = []
    for _, alert in alerts.iterrows():
        key = f'{alert["League"]}_{alert["id"]}'
        marker = '🆕 ' if key in new_levels else ''
        lines.append(f'{marker}{alert["Live"]:.0f} {alert["excite_cat"]}: {alert["Score"]}, '
                     f'{alert["Progress"]}, {alert["Broadcast_Display"]}')
    priority = 4 if 2 in new_levels.values() else 2
    send_push(f'Games to watch: {len(alerts)}', '\n'.join(lines), priority)

# Remember the levels for next time
save_state(sent)

