import requests
import json
import pprint
import pandas as pd
from datetime import datetime

sport = 'baseball'
league = 'mlb'
date = datetime.today().strftime('%Y%m%d')

url = 'https://site.api.espn.com/apis/site/v2/sports/' + sport + '/' + league + '/scoreboard?dates=' + date

odds_response = requests.get(url)

if odds_response.status_code != 200:
    print(f'Failed to get data: status_code {odds_response.status_code}, response body {odds_response.text}')

else:
    events_json = odds_response.json()
    print('Number of events:', len(events_json))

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

all_games = []
for event in events_json['events']:
    date = event['date']
    name = event['name']
    shortName = event['shortName']

    all_games.append({
        'datetime': event['date'],
        'name': event['name'],
        'shortName': event['shortName'],
        'year': event['season']['year'],
        'stage': event['season']['slug'],
        'timeValid': event['competitions'][0]['timeValid'],
        'recent': event['competitions'][0]['recent'],
        'wasSuspended': event['competitions'][0]['wasSuspended'],
        'venue': event['competitions'][0]['venue']['fullName'],
        'home_team_displayName': event['competitions'][0]['competitors'][0]['team']['displayName'],
        'home_team_abbrev': event['competitions'][0]['competitors'][0]['team']['abbreviation'],
        'home_team_logo': event['competitions'][0]['competitors'][0]['team']['logo'],
        'home_team_score': event['competitions'][0]['competitors'][0]['score'],
        'away_team_displayName': event['competitions'][0]['competitors'][1]['team']['displayName'],
        'away_team_abbrev': event['competitions'][0]['competitors'][1]['team']['abbreviation'],
        'away_team_logo': event['competitions'][0]['competitors'][1]['team']['logo'],
        'away_team_score': event['competitions'][0]['competitors'][1]['score'],
        'displayClock': event['competitions'][0]['status']['displayClock'],
        'period': event['competitions'][0]['status']['period'],
        'completed': event['competitions'][0]['status']['type']['completed'],
        'status_description': event['competitions'][0]['status']['type']['description'],
        'status_detail': event['competitions'][0]['status']['type']['detail'],
        'status_shortDetail': event['competitions'][0]['status']['type']['shortDetail'],
        'startDate': event['competitions'][0]['startDate']
    })

df = pd.DataFrame(all_games)
df.to_csv(sport + '_' + league + '_events.csv')
print(df)
