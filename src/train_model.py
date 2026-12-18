import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error , r2_score,mean_absolute_error
import matplotlib.pyplot as plt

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

# model =LinearRegression()
# model.fit(X_train,Y_train)
# Y_pred =model.predict(X_valid)

# mae =mean_absolute_error(Y_valid,Y_pred)
# rmse =mean_squared_error (Y_valid,Y_pred) **0.5
# r2=r2_score(Y_valid,Y_pred)
# print("\nModel Performance:")
# print("MAE:", mae)
# print("RMSE:", rmse)
# print("R2 Score:", r2)


# model_rf = RandomForestRegressor(n_estimators=100, random_state=42,n_jobs=-1)

# model_rf.fit(X_train,Y_train)
# Y_pred_rf =model_rf.predict(X_valid)

# mae_rf =mean_absolute_error(Y_valid,Y_pred_rf)
# rmse_rf =mean_squared_error (Y_valid,Y_pred_rf) **0.5
# r2_rf=r2_score(Y_valid,Y_pred_rf)
# print("\nRandom Forest Model Performance:")
# print("MAE:", mae_rf)
# print("RMSE:", rmse_rf)
# print("R2 Score:", r2_rf)



# importance = pd.Series(model_rf.feature_importances_, index=features).sort_values(ascending=False)
# print(importance)



# importance.sort_values().plot(kind="barh")

# plt.xlabel("Feature Importance")
# plt.ylabel("Features")
# plt.title("Feature Importance in Random Forest Model")
# plt.show()


models ={
    "Randomforest 100":RandomForestRegressor(n_estimators=100, random_state=42,n_jobs=-1),
    "Randomforest 200":RandomForestRegressor(n_estimators=200, random_state=42,n_jobs=-1),
    "Randomforest deep":RandomForestRegressor(n_estimators=200, random_state =42,n_jobs=-1,max_depth=25),
    "Randomforest leaf":RandomForestRegressor(n_estimators=200, random_state =42,n_jobs=-1,min_samples_leaf=2),
}



results =[]

for name , model in models.items():
    model.fit(X_train,Y_train)
    Y_pred =model.predict(X_valid)

    mae =mean_absolute_error(Y_valid,Y_pred)
    rmse =mean_squared_error (Y_valid,Y_pred) **0.5
    r2=r2_score(Y_valid,Y_pred)

    results.append({
        "Model":name,
        "MAE":mae,
        "RMSE":rmse,
        "R2":r2
    })


results_df =pd.DataFrame(results)
print("\nModel Comparison:")
print(results_df.to_string(index=False))