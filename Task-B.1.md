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

<img width="775" alt="image" src="https://github.com/Luckinber/COS30018-Intelligent-Systems-Project-B/assets/31784679/c3146f2b-a737-419d-9169-b6fabced5c54">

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

<img width="932" alt="image" src="https://github.com/Luckinber/COS30018-Intelligent-Systems-Project-B/assets/31784679/4bc911ad-eeec-449b-9031-63b3e9039378">

But the model also spits out a graph displaying the predictions after it runs and WSL2 doesn't have any graphics drivers to display that graph. To solve this I use the VS Code Jupyter extension that allows me to run the model in an "interactive window":

<img width="413" alt="image" src="https://github.com/Luckinber/COS30018-Intelligent-Systems-Project-B/assets/31784679/89e172cf-5aac-46ab-834f-07fbe156bebd">

## Summary of Codebase

The current codebase does the following:

1. Imports libraries
2. Downloads data based on chosen company
3. Prepares the data
4. Create the model
5. Train the model
6. Make predictions based on the data using the model
7. Produce a graph
