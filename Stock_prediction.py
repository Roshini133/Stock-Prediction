!pip install yfinance tensorflow scikit-learn matplotlib joblib
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib
from google.colab import files
TICKER = "AAPL"
df = yf.download(TICKER, start="2018-01-01", end="2024-12-31")
df['SMA_10'] = df['Close'].rolling(window=10).mean()
df['SMA_50'] = df['Close'].rolling(window=50).mean()
df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()# Use Close + technical indicators
feature_data = df[['Close', 'SMA_10', 'SMA_50', 'EMA_10', 'EMA_50']].values
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(feature_data)
time_step = 60
X = []
y = []
for i in range(time_step, len(scaled_data)):
    X.append(scaled_data[i-60:i, :])
    y.append(scaled_data[i, 0])  
X, y = np.array(X), np.array(y)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
df.fillna(method='bfill', inplace=True)
df.head()
model = Sequential()
model.add(GRU(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))
model.add(GRU(64))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(optimizer=Adam(0.001), loss='mean_squared_error')
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32,
    verbose=1
)
plt.figure(figsize=(10,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title(f'{TICKER} GRU Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
pred_test = model.predict(X_test)
pred_test_prices = scaler.inverse_transform(np.hstack((pred_test, np.zeros((pred_test.shape[0],4)))))[:,0]
y_test_prices = scaler.inverse_transform(np.hstack((y_test.reshape(-1,1), np.zeros((y_test.shape[0],4)))))[:,0]
plt.figure(figsize=(12,6))
plt.plot(y_test_prices, color='blue', label='Actual Price')
plt.plot(pred_test_prices, color='red', label='Predicted Price')
plt.title(f'{TICKER} Actual vs Predicted (Test Set)')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()
model.save("gru_stock_model.keras")
joblib.dump(scaler, "scaler.save")
print("Model and scaler saved!")
future_days = 30
last_60 = feature_data[-60:]
X_input = scaler.transform(last_60).reshape(1,60,5)
predicted_future = []
for i in range(future_days):
    pred_scaled = model.predict(X_input)
    pred_price = scaler.inverse_transform(np.hstack((pred_scaled, np.zeros((1,4)))))[:,0][0]
    predicted_future.append(pred_price)
    last_features = X_input[0,1:,:]
    new_row = np.array([pred_scaled[0,0], last_features[-1,1], last_features[-1,2], last_features[-1,3], last_features[-1,4]])
    X_input = np.vstack([last_features, new_row]).reshape(1,60,5)
plt.figure(figsize=(12,6))
plt.plot(range(1,future_days+1), predicted_future, color='green', marker='o')
plt.title(f'{TICKER} 30-Day Future Forecast')
plt.xlabel('Day')
plt.ylabel('Predicted Price')
plt.grid(True)
plt.show()
test_df = pd.DataFrame({
    'Actual': y_test_prices,
    'Predicted': pred_test_prices
})
test_df.to_csv('test_predictions.csv', index=False)
future_df = pd.DataFrame({
    'Day': range(1,future_days+1),
    'Predicted_Price': predicted_future
})
future_df.to_csv('future_30day_forecast.csv', index=False)
print("CSV files saved: test_predictions.csv and future_30day_forecast.csv")
files.download('test_predictions.csv')
files.download('future_30day_forecast.csv')
