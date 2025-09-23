import pandas as pd
import os
import json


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


for path in os.listdir():
    if path[:6] == 'output':
        print(path)

        df = pd.read_json(path)

        bookmakers_df = df['bookmakers'].apply(flatten)
        bookmakers_df = pd.DataFrame(bookmakers_df.tolist())
        df = pd.concat([df.drop(columns=['bookmakers']), bookmakers_df], axis=1)
        # df.to_csv('odds_api_output.csv')

        key_cols = df.filter(regex=r'^\d+_key$')
        price_cols = df.filter(regex=r'^\d+_markets_0_outcomes_0_price$')

        # Convert American odds to fractional percentages
        for col in price_cols:
            df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
            df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))

        price_per_cols = [col + '_per' for col in price_cols]
        df['h2h_home_avg'] = df[price_per_cols].mean(axis=1)
        keep_cols = (['id', 'sport_key', 'commence_time', 'sport_title', 'home_team', 'away_team'] +
                     key_cols.columns.tolist() + price_cols.columns.tolist() + price_per_cols + ['h2h_home_avg'])
        df = df[keep_cols]
        print(df)
        df.to_csv('odds_api_' + path[:-5] + '_clean.csv')
