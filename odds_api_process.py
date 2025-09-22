import pandas as pd
import json

df = pd.read_json('output.json')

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

bookmakers_df = df['bookmakers'].apply(flatten)
bookmakers_df = pd.DataFrame(bookmakers_df.tolist())
df = pd.concat([df.drop(columns=['bookmakers']), bookmakers_df], axis=1)
print(df)
# df.to_csv('odds_api_output.csv')

key_cols = df.filter(regex=r'^\d+_key$')
price_cols = df.filter(regex=r'^\d+_markets_0_outcomes_0_price$')
df['h2h_avg'] = price_cols.mean(axis=1)
keep_cols = (['id', 'sport_key', 'sport_title', 'home_team', 'away_team'] + key_cols.columns.tolist() +
             price_cols.columns.tolist() + ['h2h_avg'])
df = df[keep_cols]
print(df)
df.to_csv('odds_api_output_clean.csv')
