import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df=pd.read_csv('./data/train.csv')

df['datetime'] =pd.to_datetime(df['datetime'])

df['year'] =df['datetime'].dt.year
df['month'] =df['datetime'].dt.month
df["day"]= df['datetime'].dt.day
df["hour"]= df['datetime'].dt.hour
df["day_of_week"]= df['datetime'].dt.day_of_week

features =['season', 'holiday', 'workingday', 'weather', 'temp', 'atemp', 'humidity', 'windspeed', "year","month","day","hour","day_of_week"]

X=df[features]
Y=df['count']
print(X.head())
print(Y.head())


split_index = int(len(df)*0.8)
X_train=X[:split_index]
X_valid=X[split_index:]
Y_train=Y[:split_index]
Y_valid=Y[split_index:]
print("\nTraining data:")
print("X_train:", X_train.shape)
print("y_train:", Y_train.shape)

print("\nValidation data:")
print("X_valid:", X_valid.shape)
print("y_valid:", Y_valid.shape)




model_rf=RandomForestRegressor(n_estimators=200, random_state =42,n_jobs=-1,max_depth=25)
model_rf.fit(X,Y)


joblib.dump(model_rf,'./models/random_forest_model.pkl')
print("Random Forest model saved as 'random_forest_model.pkl' in the 'models' directory.")
