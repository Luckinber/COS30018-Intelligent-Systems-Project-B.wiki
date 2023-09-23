# Task B.2

## Refactoring

The original version of the predicter was a monolithic script that made updating and changing the code very hard, for this reason I separated out the script into 3 main functions and a runtime script (at the end). Now that this refactoring has been done, I can adjust code easier and make improvements to different parts of the code.

### Runtime Script

```python
if __name__ == '__main__':
    # Default params that must be set
    COMPANY = 'TSLA'
    START_DATE = '2015-01-01'
    END_DATE = '2022-12-31'
    PRICE_VALUE = 'Close'
    # Generate the dataset based on the company and the dates
    dataset = load_data(COMPANY, START_DATE, END_DATE)
    # Generate the model based on the training data
    model = build_model(dataset['column_x_train'][PRICE_VALUE], dataset['column_y_train'][PRICE_VALUE])
    # Run the predictions based on the model and testing data
    predict(model, dataset['column_model_inputs'][PRICE_VALUE], dataset['column_scaler'][PRICE_VALUE], dataset['column_actual_prices'][PRICE_VALUE])
```

## `load_data` Function

The load function uses the `yfinance` library to download stock data for a provided company over a provided period and then prepares that data to be used as training and testing data for a machine learning model

```python
def load_data(company, start_date, end_date, save=True, refresh=True, data_dir='data', prediction_days=60, predict_window=60,
                split_by_date=False, test_start_date='2020-01-01', test_size=0.2,
                feature_columns=['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']):
```

### Load Parameters

* `company` (str) : The company you want to train on, examples include AAPL, TESL, etc.
* `start_date` (str) : The start date for the data
* `end_date` (str) : The end date for the data
* `save` (bool) : Whether to save the data locally if it doesn't already exist, default is True
* `refresh` (bool) : Whether to redownload data even if it exists, default is True
* `data_dir` (str) : Directory to store data, default is 'data'
* `prediction_days` (int) : How far ahead the final prediction should be, default is 60 (e.g in 60 days)
* `prediction_window` (int) : The historical sequence length used to predict, default is 60
* `split_by_date` (bool) : Whether we split the dataset into training/testing by date, setting it to False will split datasets base on test_size
* `test_size` (float) : Ratio for test data, default is 0.2 (20% testing data)
* `feature_columns` (list) : The list of features to use to feed into the model, default is everything grabbed from yahoo

### Saving

One of the main improvements added is the ability to choose if you wish to save the data and to use that saved data if it is already downloaded. If refresh is set in the func params, it will download and overwrite the data even if it's local already.

```python
# Creates data directory if it doesn't exist
if not os.path.isdir(data_dir):
    os.mkdir(data_dir)

# Shorthand for provided data path and generated filename
df_file_path = os.path.join(data_dir, f'{company}_{start_date}-{end_date}.csv')

# Checks if data file with same data exists
if os.path.exists(df_file_path) and not refresh:
    # If file exists and data shouldn't be updated, import as pandas data frame object
    # 'index_col=0' makes the date the index rather than making a new coloumn
    df = pd.read_csv(df_file_path, index_col=0)
else:
    # If file doesn't exist, download data from yahoo
    df = yf.download(company, start=start_date, end=end_date, progress=False)
    # Save data to data file for loading next run if saving is on
    if save:
        df.to_csv(df_file_path)
```

### Load Returns

The next big improvement made is the aggregation of the dataframe and processed data into a dictionary called dataset, this is what is returned. This dataset has the following structure:

* `dataset`
  * `df` : This is the original dataframe that contains the stock data
  * `column_scaler` : This is the scaler used to process data so it can be used to revert the scaling
  * `column_x_train` : This is the preprocessed x training data
  * `column_y_train` : This is the preprocessed y training data
  * `column_actual_prices` : This represents the real data that is compared to in the final prediction
  * `column_model_inputs` : This is the inputs used to test the model

All these elements of the dataset are further separated into feature_columns that allow the prediction to be based on things like the 'Open' price and the 'Close' price, the options are: `['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']`

## `build_model` Function

This function is rather simple and is almost directly what was provided in the original code but was separated out into a function so techniques can changed down the line.

### Build Parameters

* `x_train` (list) : The x training data
* `y_train` (list) : The y training data

### Build Returns

This function return the model used to predict future prices

## `predict` Function

The `predict` function is where everything done up to this point is actually used to predict future prices. Much like the `build_model` function, this is mostly the original code provided for now but most of the processing has been moved to the `load_data` function

### Predict Parameters

* `model` : The model previously generated to actually be tested
* `model_inputs` : The test data to be used for prediction
* `scaler` : The scaler used to process the data so it can be de-normalised
* `actual_prices` (list) : The prices downloaded from yahoo to compare against
* `prediction_days` (int) : How far ahead the final prediction should be, default is 1 (e.g in 60 days)

### Predict Returns

This function doesn't return anything as of yet but it produces a graph much like this:

![image](https://github.com/Luckinber/COS30018-Intelligent-Systems-Project-B/assets/31784679/2ac5fe68-89a7-4114-b127-267176ff102c)

And it spits out a prediction for the requested time (default 60 days ahead):

```none
Prediction: [[128.59573]]
```
