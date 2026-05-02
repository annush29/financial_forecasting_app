import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Financial Forecasting App", layout="wide")

st.title("Financial Forecasting App")
st.subheader("Financial Forecasting Dashboard")

st.write(
    "This interactive application enables the analysis and forecasting of financial performance "
    "for leading technology companies, supporting data-driven insights and decision-making."
)

companies = {
    "Apple Inc.": "AAPL",
    "Microsoft Corporation": "MSFT",
    "Alphabet Inc.": "GOOGL",
    "Amazon.com Inc.": "AMZN",
    "NVIDIA Corporation": "NVDA"
}

st.sidebar.title("Application Controls")

selected_company = st.sidebar.selectbox(
    "Select a technology company:",
    list(companies.keys())
)

ticker = companies[selected_company]

start_date = st.sidebar.date_input(
    "Start date",
    pd.to_datetime("2015-01-01")
)

end_date = st.sidebar.date_input(
    "End date",
    pd.to_datetime("2024-12-31")
)

selected_model = st.sidebar.selectbox(
    "Select forecasting model:",
    ["Linear Regression", "Random Forest"]
)

forecast_days = st.sidebar.slider(
    "Forecast horizon (days)",
    min_value=30,
    max_value=180,
    value=90,
    step=30
)

data = yf.download(
    ticker,
    start=start_date,
    end=end_date,
    auto_adjust=False,
    progress=False
)

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data.reset_index()

if data.empty:
    st.error("No data available. Please check the selected period or internet connection.")
else:
    price_column = "Adj Close" if "Adj Close" in data.columns else "Close"

    data["Date"] = pd.to_datetime(data["Date"])
    data[price_column] = pd.to_numeric(data[price_column], errors="coerce")
    data = data.dropna(subset=["Date", price_column])

    latest_price = data[price_column].iloc[-1]
    first_price = data[price_column].iloc[0]
    price_change = latest_price - first_price
    percentage_change = (price_change / first_price) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Latest Price", f"${latest_price:.2f}")
    col2.metric("Price Change", f"${price_change:.2f}")
    col3.metric("Percentage Change", f"{percentage_change:.2f}%")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Historical Data", "Forecasting Model", "Model Evaluation", "Dataset Preview"]
    )

    with tab1:
        st.subheader("Stock Price Evolution")

        historical_fig = go.Figure()

        historical_fig.add_trace(
            go.Scatter(
                x=data["Date"],
                y=data[price_column],
                mode="lines",
                name="Historical Price"
            )
        )

        historical_fig.update_layout(
            title=f"Stock Price Evolution of {selected_company}",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            template="plotly_white",
            height=600
        )

        st.plotly_chart(historical_fig, use_container_width=True)

        st.write(
            "The chart illustrates the historical evolution of stock prices, highlighting trends "
            "and fluctuations over time. This visualization supports the analysis of financial "
            "performance and provides a basis for forecasting future values."
        )

    model_data = data[["Date", price_column]].copy()
    model_data["Time"] = np.arange(len(model_data))
    model_data["Lag_1"] = model_data[price_column].shift(1)
    model_data["Lag_2"] = model_data[price_column].shift(2)
    model_data["Lag_3"] = model_data[price_column].shift(3)
    model_data["Rolling_Mean_7"] = model_data[price_column].rolling(window=7).mean()
    model_data["Rolling_Mean_30"] = model_data[price_column].rolling(window=30).mean()
    model_data = model_data.dropna()

    features = ["Time", "Lag_1", "Lag_2", "Lag_3", "Rolling_Mean_7", "Rolling_Mean_30"]

    X = model_data[features]
    y = model_data[price_column]

    split_index = int(len(model_data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    if selected_model == "Linear Regression":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=200, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    last_prices = list(model_data[price_column].tail(30))
    future_predictions = []
    last_time = model_data["Time"].iloc[-1]

    for i in range(forecast_days):
        next_time = last_time + i + 1

        lag_1 = last_prices[-1]
        lag_2 = last_prices[-2]
        lag_3 = last_prices[-3]
        rolling_mean_7 = np.mean(last_prices[-7:])
        rolling_mean_30 = np.mean(last_prices[-30:])

        next_features = pd.DataFrame(
            [[next_time, lag_1, lag_2, lag_3, rolling_mean_7, rolling_mean_30]],
            columns=features
        )

        next_prediction = model.predict(next_features)[0]
        future_predictions.append(next_prediction)
        last_prices.append(next_prediction)

    future_dates = pd.date_range(
        start=model_data["Date"].iloc[-1] + pd.Timedelta(days=1),
        periods=forecast_days,
        freq="D"
    )

    with tab2:
        st.subheader(f"{selected_model} Forecasting Model")

        forecast_fig = go.Figure()

        forecast_fig.add_trace(
            go.Scatter(
                x=model_data["Date"].iloc[:split_index],
                y=y_train,
                mode="lines",
                name="Training Data"
            )
        )

        forecast_fig.add_trace(
            go.Scatter(
                x=model_data["Date"].iloc[split_index:],
                y=y_test,
                mode="lines",
                name="Actual Values"
            )
        )

        forecast_fig.add_trace(
            go.Scatter(
                x=model_data["Date"].iloc[split_index:],
                y=y_pred,
                mode="lines",
                name="Predicted Values"
            )
        )

        forecast_fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=future_predictions,
                mode="lines",
                name=f"Future Forecast ({forecast_days} days)"
            )
        )

        forecast_fig.update_layout(
            title=f"{selected_model} Forecast for {selected_company}",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            template="plotly_white",
            height=600
        )

        st.plotly_chart(forecast_fig, use_container_width=True)

        st.write(
            "The forecasting section compares actual stock prices with predicted values generated "
            "by the selected model. The future forecast is generated according to the selected "
            "forecast horizon from the sidebar."
        )

    with tab3:
        st.subheader("Model Evaluation")

        metric_col1, metric_col2 = st.columns(2)

        metric_col1.metric("MAE", round(mae, 2))
        metric_col2.metric("RMSE", round(rmse, 2))

        st.write(
            "Mean Absolute Error and Root Mean Squared Error are used to evaluate the difference "
            "between actual and predicted values. Lower values indicate better predictive performance."
        )

        comparison_data = pd.DataFrame({
            "Date": model_data["Date"].iloc[split_index:].values,
            "Actual Value": y_test.values,
            "Predicted Value": y_pred
        })

        st.dataframe(comparison_data.tail(20), use_container_width=True)

    with tab4:
        st.subheader("Dataset Preview")

        st.write("The table below presents the most recent observations from the selected dataset.")

        st.dataframe(
            data[["Date", "Open", "High", "Low", "Close", price_column, "Volume"]].tail(20),
            use_container_width=True
        )

        st.write(
            f"The selected target variable for forecasting is **{price_column}**, as it reflects "
            "the adjusted evolution of the stock price over time."
        )
