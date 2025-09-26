import requests
import json
import pandas as pd

#----------------------------------------------------------------------------------------------------------------------#
# USER INPUT - SELECT IN-PLAY SPORTS                                                                                   #
#----------------------------------------------------------------------------------------------------------------------#
sports = ['baseball_mlb']
# other sports:
#    NCAAF: 'football_ncaa'
#    WNBA: 'baseball_mlb'
#----------------------------------------------------------------------------------------------------------------------#

# --- Helper function to recursively flatten a dict ---
def flatten(obj, parent_key='', sep='_'):
    """Recursively flattens dicts and lists of unknown depth."""
    items = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            items.extend(flatten(v, new_key, sep=sep).items())
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            items.extend(flatten(v, new_key, sep=sep).items())
    else:
        items.append((parent_key, obj))
    return dict(items)


# An api key is emailed to you when you sign up to a plan
# Get a free API key at https://api.the-odds-api.com/
API_KEY = '3237b6a85b44e366cd0123e6204d9de3'
REGIONS = 'us'  # uk | us | eu | au. Multiple can be specified if comma delimited
MARKETS = 'h2h'  # h2h | spreads | totals. Multiple can be specified if comma delimited
ODDS_FORMAT = 'american'  # decimal | american
DATE_FORMAT = 'iso'  # iso | unix

for s in sports:
    SPORT = s # use the sport_key from the /sports endpoint below, or use 'upcoming' to see the next 8 games across all sports

    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    #
    # Now get a list of live & upcoming games for the sport you want, along with odds for different bookmakers
    # This will deduct from the usage quota
    # The usage quota cost = [number of markets specified] x [number of regions specified]
    # For examples of usage quota costs, see https://the-odds-api.com/liveapi/guides/v4/#usage-quota-costs
    #
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

    odds_response = requests.get(
        f'https://api.the-odds-api.com/v4/sports/{SPORT}/odds',
        params={
            'api_key': API_KEY,
            'regions': REGIONS,
            'markets': MARKETS,
            'oddsFormat': ODDS_FORMAT,
            'dateFormat': DATE_FORMAT,
        }
    )

    if odds_response.status_code != 200:
        print(f'Failed to get odds: status_code {odds_response.status_code}, response body {odds_response.text}')

    else:
        odds_json = odds_response.json()
        print('Number of events:', len(odds_json))

        # Check the usage quota
        print('Remaining requests', odds_response.headers['x-requests-remaining'])
        print('Used requests', odds_response.headers['x-requests-used'])

    with open("output_" + s + ".json", "w") as f:
        json.dump(odds_json, f, indent=4)

    # df = pd.DataFrame(odds_json)
    # bookmakers_df = df['bookmakers'].apply(flatten)
    # bookmakers_df = pd.DataFrame(bookmakers_df.tolist())
    # df = pd.concat([df.drop(columns=['bookmakers']), bookmakers_df], axis=1)
    #
    # key_cols = df.filter(regex=r'^\d+_key$')
    # price_cols = df.filter(regex=r'^\d+_markets_0_outcomes_0_price$')
    #
    # # Convert American odds to fractional percentages
    # for col in price_cols:
    #     df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
    #     df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))
    #
    # price_per_cols = [col + '_per' for col in price_cols]
    # df['h2h_home_avg'] = df[price_per_cols].mean(axis=1)
    # keep_cols = (['id', 'sport_key', 'commence_time', 'sport_title', 'home_team', 'away_team'] +
    #              key_cols.columns.tolist() + price_cols.columns.tolist() + price_per_cols + ['h2h_home_avg'])
    # df = df[keep_cols]
    # print(df)
    # df.to_csv('odds_api_output_' + s + '_clean.csv')
