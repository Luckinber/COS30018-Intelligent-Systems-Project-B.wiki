# Task B.1

## Setup and Preparing Environment

In my setup I ensured [Python](https://pip.pypa.io/en/stable/installation/) and [Pip](https://pip.pypa.io/en/stable/installation/) were installed then I create a python virtual environment to install my dependencies in:

```bash
python -m venv venv
```

As I'm on Linux (WSL2 in Windows), I sourced the virtual environment by running

```bash
source venv/bin/activate
```

I then installed the requirement libraries with:

```bash
pip install -r requirements.txt
```

### My Setup Running

![image](Assets/B.1-setup.png)

### My Requirements File

These libraries were derived from the program as it is now but will change as time goes on

```text
numpy
matplotlib
pandas
tensorflow
scikit-learn
pandas-datareader
yfinance
```

## Running the Model

As I'm running the model in my cli I can do quick testing with this:

```bash
python stock_prediction.py
```

![image](Assets/B.1-running.png)

But the model also spits out a graph displaying the predictions after it runs and WSL2 doesn't have any graphics drivers to display that graph. To solve this I use the VS Code Jupyter extension that allows me to run the model in an "interactive window":

![image](Assets/B.1-predictions.png)

## Summary of Codebase

The current codebase does the following:

1. Imports libraries
2. Downloads data based on chosen company
3. Prepares the data
4. Create the model
5. Train the model
6. Make predictions based on the data using the model
7. Produce a graph
