import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR

# Function to load CSV data
def get_data(filename):
    data = pd.read_csv(filename)
    dates = np.arange(len(data))  # Just use row numbers as "dates" (or parse actual dates if needed)
    prices = data["Close"].values
    return dates.reshape(-1, 1), prices

# Function to train and predict
def predict_price(dates, prices, x):
    # Create and fit models
    svr_lin = SVR(kernel='linear', C=1e3)
    svr_poly = SVR(kernel='poly', C=1e3, degree=2)
    svr_rbf = SVR(kernel='rbf', C=1e3, gamma=0.1)

    svr_lin.fit(dates, prices)
    svr_poly.fit(dates, prices)
    svr_rbf.fit(dates, prices)

    # Plot
    plt.scatter(dates, prices, color='black', label='Data')
    plt.plot(dates, svr_rbf.predict(dates), color='red', label='RBF model')
    plt.plot(dates, svr_lin.predict(dates), color='green', label='Linear model')
    plt.plot(dates, svr_poly.predict(dates), color='blue', label='Polynomial model')
    plt.xlabel('Day')
    plt.ylabel('Price')
    plt.legend()
    plt.savefig('Stock.png')
    print("The graph was saved as Stock.png")

    # Convert x into 2D array
    x = np.array(x).reshape(-1, 1)

    return (
        svr_rbf.predict(x)[0],
        svr_lin.predict(x)[0],
        svr_poly.predict(x)[0]
    )

# Usage
dates, prices = get_data('C:/Users/vedan/OneDrive/Desktop/PROJECTS/Python Projects/Stock Price Predictor/stock1.csv')  #path of your csv file
predicted_price = predict_price(dates, prices, 29)

print("Predicted prices for day 29:")
print("RBF: ", predicted_price[0])
print("Linear: ", predicted_price[1])
print("Polynomial: ", predicted_price[2])
