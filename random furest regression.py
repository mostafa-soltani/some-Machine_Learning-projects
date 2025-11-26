import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

df = pd.read_csv('C:/Users/PARDAZESHGARAN/Documents/temp/Housing.csv')


encoder =LabelEncoder()

encoder.fit(['yes','no'])

df['mainroad'] = encoder.transform(df[['mainroad']])
df['guestroom'] = encoder.transform(df[['guestroom']])
df['basement'] = encoder.transform(df[['basement']])
df['hotwaterheating'] = encoder.transform(df[['hotwaterheating']])
df['airconditioning'] = encoder.transform(df[['airconditioning']])
df['prefarea'] = encoder.transform(df[['prefarea']])


encod = LabelEncoder()
encod.fit(['furnished','semi-furnished','unfurnished'])
df['furnishingstatus'] = encod.transform(df[['furnishingstatus']])


scaller = StandardScaler()
scaller.fit(df[['area']])
df[['area']]= scaller.transform(df[['area']])

x = df[['area', 'bedrooms', 'bathrooms', 'stories', 'mainroad',
       'guestroom', 'basement', 'hotwaterheating', 'airconditioning',
       'parking', 'prefarea', 'furnishingstatus']].values

y = df[['price']]

scaler = StandardScaler()
scaler.fit(y)
y = scaler.transform(y).ravel()

train_x,test_x,train_y,test_y = train_test_split(x,y,test_size=0.2,random_state=4)

rf = RandomForestRegressor(n_estimators=500,random_state=42)
rf.fit(train_x,train_y)
yhat = rf.predict(test_x)


print("Mean absolute error: %.2f" % np.mean(np.absolute(test_y - yhat)))
print("Residual sum of squares (MSE): %.2f" % np.mean((test_y-yhat) ** 2))
print(f'r2 score is {r2_score(test_y,yhat)}')


