
import pandas as pd
df = pd.read_csv('data/employees.csv')
top = df.sort_values('rating', ascending=False).head(20)
top.to_csv('data/top_performers.csv', index=False)
print('Saved data/top_performers.csv')
