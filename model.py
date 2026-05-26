import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

#load data csv file 
df = pd.read_csv('data.csv')

#select 3 columns(X - Inputs)
X = df[['area', 'bedrooms', 'bathroom']]

#Select house price(y - Target)
y = df['price']

#train AI model
model = LinearRegression()
model.fit(X, y)

#save train model
with open('house_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("AI model trained using data.csv and saved as house_model.pkl")
