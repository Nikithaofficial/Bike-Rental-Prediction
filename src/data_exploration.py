import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv('./data/train.csv')
print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())


df['datetime'] =pd.to_datetime(df['datetime'])

df['year'] =df['datetime'].dt.year
df['month'] =df['datetime'].dt.month
df["day"]= df['datetime'].dt.day
df["hour"]= df['datetime'].dt.hour
df["day_of_week"]= df['datetime'].dt.day_of_week

print(df.head())


#does time effect rental 

# hourly_rental = df.groupby("hour")["count"].mean()

# plt.plot(hourly_rental.index, hourly_rental.values)
# plt.xlabel("Hour")
# plt.ylabel("Average Rentals")
# plt.title("Rental Patterns by Hour")
# plt.show()


# #temp v/s count
# plt.scatter(df['temp'],df['count'])
# plt.xlabel("Temperature")
# plt.ylabel("Count")
# plt.title("Relationship between Temperature and Bike Rentals")
# plt.show()


# season_rental =df.groupby("season")["count"].mean()
# print(season_rental)
# season_rental.plot(kind="bar", figsize=(8, 5))
# plt.xlabel("Season")
# plt.ylabel("Average Rentals")
# plt.title("Rental Patterns by Season")
# plt.show()

# workingday_rental =df.groupby("workingday")["count"].mean()
# print(workingday_rental)
# workingday_rental.plot(kind="bar")
# plt.xlabel("Working Day")
# plt.ylabel("Average Rentals")
# plt.title("Rental Patterns by Working Day")
# plt.show()

# weather_rental =df.groupby("weather")["count"].mean()
# print(weather_rental)
# weather_rental.plot(kind="bar")
# plt.xlabel("Weather")
# plt.ylabel("Average Rentals")
# plt.title("Rental Patterns by Weather")
# plt.show()



working_hour = df.groupby(["hour","workingday"])["count"].mean().unstack()
plt.plot(working_hour.index, working_hour[0], label="Non-Working Day")
plt.plot(working_hour.index, working_hour[1], label="Working Day")
plt.xlabel("Hour")
plt.ylabel("Average Rentals")
plt.title("Rental Patterns by Hour and Working Day")
plt.legend()
plt.grid(True)
plt.show()