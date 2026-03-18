import sqlite3, pandas as pd
conn = sqlite3.connect("price_series.db")
df = pd.read_sql("SELECT url, date, price FROM prices ORDER BY date DESC LIMIT 10", conn)
print(df)
