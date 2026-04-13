def create_features(df):
    df['lag1'] = df['Cases'].shift(1)
    df['lag2'] = df['Cases'].shift(2)
    df['lag7'] = df['Cases'].shift(7)

    df['rolling_mean'] = df['Cases'].rolling(window=7).mean()

    df = df.dropna()

    return df