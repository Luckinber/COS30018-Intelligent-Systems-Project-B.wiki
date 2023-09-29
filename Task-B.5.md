# Machine Learning 2

## v0.5 Redesign

In the proccess of this task it was decided to redesign major parts of the project. The main reason for this was that the previous design was hard to understand and scale. The new design is focused on understandable nameing of both functions and variables.

### Major Changes

- `load_data`'s functionality was split into two functions: `load_data` and `prepare_data`.
- `dataset` is now no longer a collection of smaller dictionaries for each feature, but a single dictionary containing all features.
- The training data now has a shape of `(n, sequence_length, 6)` instead of `(n, sequence_length, 1)`.
- This new shape allows the model to train on multiple features at once.
- Prediction is now done with all features at once and relegated to a single function.
- Prediction can now be done multiple days ahead.
- `predict` now returns a dataframe with all features and the predicted values.

## Function Changes

### `load_data` Function

```python
def load_data(company, start_date, end_date, refresh=True, save=True, data_dir='data'):
    # Loads data from Yahoo Finance source.
    # Params:
    #   company     (str)   : The company you want to train on, examples include AAPL, TESL, etc.
    #   start_date  (str)   : The start date for the data
    #   end_date    (str)   : The end date for the data
    #   refresh     (bool)  : Whether to redownload data even if it exists, default is True
    #   save        (bool)  : Whether to save the data locally if it doesn't already exist, default is True
    #   data_dir    (str)   : Directory to store data, default is 'data'
    # Returns:
    #   dataset     (dict)  : The dataset dictionary containing the df

    # Creates data directory if it doesn't exist
    if not os.path.isdir(data_dir):
        os.mkdir(data_dir)
        
    # Shorthand for provided data path and generated filename
    df_file_path = os.path.join(data_dir, f'{company}_{start_date}-{end_date}.csv')

    # Checks if data file with same data exists
    if os.path.exists(df_file_path) and not refresh:
        # If file exists and data shouldn't be updated, import as pandas data frame object
        # index_col='Date' makes the date the index rather than making a new coloumn
        df = pd.read_csv(df_file_path, parse_dates=True, index_col='Date')
    else:
        # If file doesn't exist, download data from yahoo
        df = yf.download(company, start=start_date, end=end_date, progress=False)
        # Save data to data file for loading next run if saving is on
        if save:
            df.to_csv(df_file_path)
    
    # Drop NaNs
    df.dropna(inplace=True)

    return df
```

The `load_data` function now only loads the data from the Yahoo Finance API and returns it as a pandas dataframe. The data is also saved to a csv file for later use. The function also checks if the data file already exists and if it does, it will load the data from the file instead of downloading it again. This is useful for when you want to train on the same data multiple times.

### `prepare_data` Function

```python
def prepare_data(df, sequence_length=60, split=0.2, feature_columns=['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']):
    # Scales, normalizes and splits the data into training and testing data
    # Params:
    #   df              (df)        : The dataframe to be processed
    #   sequence_length (int)       : The historical sequence length used to predict
    #   split           (float, str): The percentage of data to be used for testing or the date to split the data on
    #   feature_columns (list)      : The list of features to use to feed into the model, default is everything grabbed from yahoo
    # Returns:
    #   dataset         (dict)      : The dataset dictionary containing the df, train_df, test_df, scaler, x_train, y_train, x_test, y_test, model_inputs

    # make sure that the passed feature_columns exist in the dataframe
    for column in feature_columns:
        assert column in df.columns, f'{column} does noxt exist in the dataframe.'

    # Determine whether split is a date or a percentage
    split_is_date = isinstance(split, str) and isinstance(datetime.strptime(split, '%Y-%m-%d'), datetime)
    split_is_float = isinstance(split, float) and 0 < split < 1

    # Ensure that split is valid
    assert split_is_date or split_is_float, f'split must be a float between 0 and 1 or a string (\'yyyy-mm-dd\')'

    # If split is false, split the dataframe into training and testing data based on the split
    if split_is_float:
        # Convert the split percentage to an index
        train_start = int((1 - split) * len(df))
        # train_df contains all values before that index
        train_df = df[:train_start]
        # test_df contains all values after that index
        test_df = df[train_start:]
    # If split is a date, split the dataframe into training and testing based on that date
    else:
        # train_df contains all values before test_start_date
        train_df = df[df.index < split]
        # test_df contains all values after test_start_date
        test_df = df[df.index > split]

    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df[feature_columns].values)

    # Prepare training data
    x_train, y_train = [], []
    for i in range(sequence_length, len(train_df)):
        # Add the previous sequence_length values to x_train
        x_train.append(scaled_data[i - sequence_length: i])
        # Add the current value to y_train
        y_train.append(scaled_data[i])

    # Prepare testing data
    x_test, y_test = [], []
    for i in range(len(train_df), len(df)):
        # Add the previous sequence_length values to x_test
        x_test.append(scaled_data[i - sequence_length: i])
        # Add the current value to y_test
        y_test.append(scaled_data[i])

    # Convert them into numpy arrays
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_test, y_test = np.array(x_test), np.array(y_test)

    # Create model inputs from the last sequence_length values from the original dataset
    model_inputs = x_test[-1]

    # Reshape the model_inputs to be 3-dimensional in the form [number of samples, sequence length, number of features]
    model_inputs = np.reshape(model_inputs, (1, sequence_length, len(feature_columns)))

    # Create dataset dictionary
    dataset = {
        'stock_df': df.copy(),
        'train_df': train_df,
        'test_df': test_df,
        'scaler': scaler,
        'x_train': x_train,
        'y_train': y_train,
        'x_test': x_test,
        'y_test': y_test,
        'model_inputs': model_inputs
    }

    return dataset
```

The `prepare_data` function now takes the dataframe returned by `load_data` and splits it into training and testing data. The function returns a dictionary containing all the data needed to train and test the model. The creation of this dictionary was streamlined as it no longer needs to have nested dictionaries for each feature. The readability of the function was greatly improved because of this.

### `predict` Function

```python
def predict(model, scaler, x_test, dates, predictions=1, feature_columns=['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']):
    # Uses model and data to make prediction
    # Params:
    #   model           (model) : The model previously generated to actually be tested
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
        prediction = model.predict(x_test)
        
        # Add the prediction to the x_test so that it can be used to predict the next day
        x_test = np.concatenate((x_test, prediction[:, np.newaxis, :]), axis=1)
        # Remove the first value of x_test to keep the shape correct
        x_test = np.delete(x_test, 0, axis=1)
        
        # Inverse transform the prediction to get the actual price
        prediction = scaler.inverse_transform(prediction)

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

The `predict` function now takes the model, scaler, x_test data and dates and returns a dataframe with the predicted values. The function also allows for multiple days to be predicted at once. The function also now returns the predicted values as a dataframe instead of a numpy array. This makes it easier to work with the data and plot it.

## Multivariate, Multistep Predictions

With all these changes the stock prediction program can now predict multiple days ahead and on multiple features at once. This is a major improvement over the previous version of the program and I am now confident that this program is actually useful. That's not to say that there isn't room for improvement, but I am very happy with it as it is.

![Image](Assets/B.5/Multiday-Prediction.png)
