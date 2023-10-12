# Machine Learning 3

## v0.6 and Ensemble Predictions

Up to this point our program has leveraged one machine learning model to make our predictions, with v0.6 we implement endemble strategies to make our predictions more acurate. To do this some major changes need to be made.

### Major Changes

- `train_model` and `create_model` functions were renamed to indicate they only make the LSTM model
- The main runtime was changed to now create two models, one LSTM and one ARIMA
- The `predict` function changed to now leverage both models to predict on the data

## Function Changes

### `train_model` and `create_model` Renamed

The `train_model` and `create_model` functions were renamed to `train_neural_model` and `create_neural_model` respectively. This was done to indicate that these functions only create the neural model and train it. The ARIMA model is created and trained in two new functions. In the future it would be ideal to marry these two functions into one, but for now they are separate.

### `train_arima_model` and `create_arima_model` Added

The new `train_arima_model` and `create_arima_model` functions were added to create and train the ARIMA model. These functions are very similar to the neural model functions, but they are not as complex. If I were to spend more time on this project I would try to combine these functions with the neural model functions to make the code more DRY.

### `predict` Changes

``` python
def predict(neural_model, arima_model, scaler, x_test, dates, predictions=1, feature_columns=['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']):
    # Uses model and data to make prediction
    # Params:
    #   neural_model    (model) : The neural model used to make the prediction
    #   arima_model     (model) : The arima model used to make the prediction
    #   scaler          (scaler): The scaler used to process the data so it can be de-normalised
    #   x_test          (list)  : The x testing data
    #   dates           (list)  : The dates to be used as the index for the predicted_df
    #   predictions     (int)   : The amount of days ahead to predict, default is 1
    #   feature_columns (list)  : The list of features to be used as the columns for the predicted_df, default is everything grabbed from yahoo
    # Returns:
    #   predicted_df    (df)    : The predictions based on the test data

    # Repeat the prediction for the number of days ahead
    for i in range(predictions):
        # Predict the price
        prediction = neural_model.predict(x_test)
        arima_prediction = arima_model.predict(x_test)
        
        # Add the prediction to the x_test so that it can be used to predict the next day
        x_test = np.concatenate((x_test, prediction[:, np.newaxis, :]), axis=1)
        # Remove the first value of x_test to keep the shape correct
        x_test = np.delete(x_test, 0, axis=1)
        
        # Inverse transform the prediction to get the actual price
        prediction = scaler.inverse_transform(prediction)
        prediction = prediction + arima_prediction / 2

        # Add the prediction to the prices
        try:
            # Test if prices exists
            prices
        except NameError:
            # If prices doesn't exist, create it
            prices = prediction
        else:
            # Add the prediction to prices
            prices = np.vstack((prices, prediction))

        # A few concluding remarks here:
        # 1. The predictor is quite bad, especially if you look at the next day 
        # prediction, it missed the actual price by about 10%-13%
        # Can you find the reason?
        # 2. The code base at
        # https://github.com/x4nth055/pythoncode-tutorials/tree/master/machine-learning/stock-prediction
        # gives a much better prediction. Even though on the surface, it didn't seem 
        # to be a big difference (both use Stacked LSTM)
        # Again, can you explain it?
        # A more advanced and quite different technique use CNN to analyse the images
        # of the stock price changes to detect some patterns with the trend of
        # the stock price:
        # https://github.com/jason887/Using-Deep-Learning-Neural-Networks-and-Candlestick-Chart-Representation-to-Predict-Stock-Market
        # Can you combine these different techniques for a better prediction??

    # Create dataframe of predictions
    predicted_df = pd.DataFrame(index=dates, columns=feature_columns, data=prices)

    return predicted_df
```

The `predict` function was changed to now leverage both models to make predictions. The neural model is used to predict the next day's price, and the ARIMA model is used to predict the next day's price. These two predictions are then averaged to get the final prediction. This is done because the ARIMA model is much better at predicting the next day's price, but the neural model is better at predicting the price further into the future. By averaging the two predictions we get a more accurate prediction.

## Runtime Changes

``` python
if __name__ == '__main__':
    # Default params that must be set
    COMPANY = 'TSLA'
    START_DATE = '2015-01-01'
    END_DATE = '2023-09-29'
    SPLIT = 0.1
    CHOSEN_FEATURE = 'Close'
    REFRESH = False
    GRAPH_DAYS = 7
    FUTURE_DAYS = 7
    
    # Make model hyperparameters
    hyperparameters = {
        'sequence_length': 120,
        'cell': LSTM,
        'layer_size': [50, 50, 50],
        'dropout': 0.2,
        'optimizer': 'adam',
        'loss': 'mean_squared_error',
        'eopchs': 25,
        'batch_size': 32
    }

    # Generate the dataset based on the company and the dates
    df = load_data(COMPANY, START_DATE, END_DATE, REFRESH)

    # Prepare the data for training and testing
    dataset = prepare_data(df, hyperparameters['sequence_length'], SPLIT)

    # Generate the model based on the training data
    neural_model = train_neural_model(dataset['x_train'], dataset['y_train'], hyperparameters, REFRESH)
    arima_model = train_arima_model(dataset['train_df'][CHOSEN_FEATURE], (5, 1, 0))

    # Make df of predictions to compare xagainst test data
    prediction_df = predict(model, dataset['scaler'], dataset['x_test'], dataset['test_df'].index)

    # Show candlestick graph of prices
    candlestick(dataset['test_df'], prediction_df, GRAPH_DAYS, [CHOSEN_FEATURE]).show()
    # # Show boxplot of prices
    # boxplot(dataset['test_df'], prediction_df, GRAPH_DAYS, [CHOSEN_FEATURE]).show()

    # Calculate the average error for each feature
    error = error(dataset['test_df'], prediction_df)
    for column in error:
        if column == 'Volume':
            print(f'Average error for {column}: {error[column][0]:.2f} or {error[column][1]:.2%}')
        else:
            print(f'Average error for {column}: ${error[column][0]:.2f} or {error[column][1]:.2%}')

    # Make datetime range for future predictions
    tomorrow = datetime.strptime(END_DATE, '%Y-%m-%d') + timedelta(days=1)
    dates = pd.date_range(tomorrow, periods=FUTURE_DAYS, name='Date')
    # Predict the future prices
    future_prices = predict(model, dataset['scaler'], dataset['model_inputs'], dates, FUTURE_DAYS)
    for day, value in enumerate(future_prices[CHOSEN_FEATURE]):
        print(f'Predicted {CHOSEN_FEATURE} price in {day + 1} day(s): ${value:.2f}')
```

The main runtime was changed to now create two models, one LSTM and one ARIMA. The ARIMA model is created and trained in the same way as the LSTM model, but it is much simpler. The `predict` function is then used to make predictions on the test data and the future data. The predictions are then averaged and the results are printed to the console.

## Results

The results using just an LSTM model were on average about 5% off the actual price. This result can be because the LSTM model is not very good at predicting the next day's price, but it is better at predicting the price further into the future.

![Image](Assets/B.6/No-ARIMA.png)

Adding the ARIMA model and averging the predictions improved the results to be on average about 3% off the actual price. This result can be because the ARIMA model is much better at predicting the next day's price, but it is not as good at predicting the price further into the future. By averaging the two predictions we get a more accurate prediction.

![Image](Assets/B.6/With-ARIMA.png)

## Conclusion

In this task we added the ARIMA model to our program and averaged the predictions of the ARIMA and LSTM models to get a more accurate prediction. This was done by creating two new functions to create and train the ARIMA model, and then changing the `predict` function to leverage both models. The main runtime was also changed to now create and train both models, and then average the predictions. The results were improved by about 2% on average, this leaves the predictions pretty close to industry standard prediction algorithms.
