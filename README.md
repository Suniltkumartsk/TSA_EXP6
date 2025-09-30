# EXP6 – Holt-Winters Method on Used Cars Dataset  
## DATE:30-09-25

## AIM  
To implement the Holt-Winters Method model using Python on the *used cars dataset* and forecast the future number of cars sold.  

---

## ALGORITHM  

1. Import the necessary libraries (`pandas`, `matplotlib`, `statsmodels`, `sklearn`).  
2. Load the dataset and extract the `Year` and `Sold_Cars` columns.  
3. Aggregate the data yearly to form a time series of car sales.  
4. Plot the yearly sales data to observe trends.  
5. Split the dataset into **training** and **testing** sets (80%-20%).  
6. Build a **Holt-Winters (Exponential Smoothing)** model with additive trend.  
7. Forecast on the test data and evaluate performance using **RMSE**.  
8. Fit the model on the full dataset and forecast the next 5 years.  
9. Plot both the test forecast and final future predictions.  

---

## CODE  

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("usedcars_with_sales.csv")

# Aggregate yearly car sales
data_yearly = data.groupby("Year")["Sold_Cars"].sum().reset_index()
data_yearly["Year"] = pd.to_datetime(data_yearly["Year"], format="%Y")
data_yearly.set_index("Year", inplace=True)

# Plot time series
data_yearly.plot(title="Total Cars Sold per Year")
plt.show()

# Split into train/test (80%-20%)
train_size = int(len(data_yearly) * 0.8)
train, test = data_yearly.iloc[:train_size], data_yearly.iloc[train_size:]

# Holt-Winters model
model = ExponentialSmoothing(train["Sold_Cars"], trend='add', seasonal=None).fit()

# Forecast on test set
test_forecast = model.forecast(len(test))

# Plot results
plt.figure(figsize=(8,5))
plt.plot(train.index, train["Sold_Cars"], label="Train")
plt.plot(test.index, test["Sold_Cars"], label="Test")
plt.plot(test.index, test_forecast, label="Forecast")
plt.legend()
plt.title("Holt-Winters Forecast on Used Cars Sales")
plt.show()

# Evaluate model performance
rmse = np.sqrt(mean_squared_error(test, test_forecast))
print("Test RMSE:", rmse)

# Final Model (on full dataset)
final_model = ExponentialSmoothing(data_yearly["Sold_Cars"], trend='add', seasonal=None).fit()
future_forecast = final_model.forecast(steps=5)   # Forecast next 5 years

# Plot final forecast
plt.figure(figsize=(8,5))
plt.plot(data_yearly.index, data_yearly["Sold_Cars"], label="Historical Sales")
plt.plot(future_forecast.index, future_forecast, label="Future Forecast", linestyle="--")
plt.legend()
plt.title("Future Sales Forecast (Holt-Winters)")
plt.show()

print("Future Forecast (next 5 years):")
print(future_forecast)
```
## OUTPUT:

# Scaled_data plot:
<img width="812" height="450" alt="image" src="https://github.com/user-attachments/assets/c95c29fa-c5c9-4aaa-bb0f-cfe9b44368f4" />

# Test prediction:
<img width="845" height="460" alt="image" src="https://github.com/user-attachments/assets/cdeb8b92-f9be-49a3-9a24-b40442b97330" />

# Model performance metrics:
# RMSE:
<img width="306" height="42" alt="image" src="https://github.com/user-attachments/assets/bb046697-6fb1-4347-82ac-f265cafea401" />

# Final prediction:
<img width="934" height="593" alt="image" src="https://github.com/user-attachments/assets/8ad95c25-86cf-4e50-bf17-15cf9441a4d1" />

## RESULT:
Thus the program run successfully based on the Holt Winters Method model.

