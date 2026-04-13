import pandas as pd

def load_data(path):
    df = pd.read_csv(path)

    # Convert Date
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

    # Sort by date
    df = df.sort_values('Date')

    return df

def preprocess(df):
    # Use DAILY CONFIRMED (important for forecasting)
    df = df[['Date', 'Daily Confirmed']]

    # Rename column
    df.rename(columns={'Daily Confirmed': 'Cases'}, inplace=True)

    # Set index
    df.set_index('Date', inplace=True)

    return df