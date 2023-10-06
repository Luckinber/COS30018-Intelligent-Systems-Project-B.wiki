# Machine Learning 3

## Ensemble Predictions

Up to this point our program has leveraged one machine learning model to make our predictions, with v0.6 we implement endemble strategies to make our predictions more acurate. To do this some major changes need to be made.

### Changes Required for Ensemble Predictions

- `train_model` changed to not only be able to create the LSTM model but also the ARIMA model
- The main runtime was changed to now create two models, one LSTM and one ARIMA
- The `predict` function changed to now leverage both models to predict on the data

## `train_model` Function Changes
