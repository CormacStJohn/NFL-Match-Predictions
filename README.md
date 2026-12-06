# Some Important Info


## Required libraries


* [polars](https://docs.pola.rs/)
* [numpy](https://numpy.org/)
* [PyTorch](https://pytorch.org/get-started/locally/)
* [nflreadpy](https://nflreadpy.nflverse.com/)
* [seaborn](https://seaborn.pydata.org/)
* [matplotlib](https://matplotlib.org/)


## Functions of Each File


### [data_cleaning.py](data_cleaning.py)


This file implements functions that help grab and format data that is required for model training and evaluation. These functions include:


* `make_schedules`, which returns a polars DataFrame of NFL match schedules, with info about each match.
* `make_rankings`, which returns a polars DataFrame of NFL fantasy rankings, formatted for later use in [schedule_formatting.py](schedule_formatting.py) and [testing.py](testing.py)
* `clean_for_training`, which cleans a dataframe of NFL schedule data as given by the `get_all_schedules` function in [schedule_formatting.py](schedule_formatting.py), and applies one-hot encoding to categorical training features.


### [main.py](main.py)


This file runs the main methods found in [model_feature_importance.py](model_feature_importance.py), [model_profitability.py](model_profitability.py), and [testing.py](testing.py). It also creates a csv file including a seven-number summary of every numeric feature used by a model.


### [model.py](model.py)

This file implements a class `NFLGamePredictor` that stores a neural network used to predict betting metrics of NFL matches using cleaned data from `schedule_formatting.get_all_schedules()`. The model tries to utilize CUDA if present, and will otherwise use the device's cpu.

For a given match, the model's features include the week of the season, whether the field belongs to the home team or is neutral, the amount of rest that each team is coming off, and fantasy rankings of many players on each team's active roster, according to data that was scraped in the days before the match took place. The model's labels include the home and away teams' scores, the point spread (`home_score` - `away_score`), and the total points scored.


### [model_feature_importance.py](model_feature_importance.py)

This file helps visualize the importance of different features in a model's predictions. Running the file or calling its main method will save a file `importance.png` to the repository's root directory, which contains visualizations of the importance of each feature in predicting each label. Importance is measured by how much a random change in a given feature impacts the mean squared error of a model's prediction.


### [model_profitability.py](model_profitability.py)


This file has a similar function to [model_feature_importance.py](model_feature_importance.py), in that it evaluates a given NFLGamePredictor. Running this file or calling its main method will create an NFLGamePredictor and test the profitability of its predictions on data that the model didn't train on. The metrics that the model bets on are spread, total, and the match result, and the method of testing profitability is as follows: the model starts with $1000, and "places" a $50 bet on a game for a given metric, according to its predicted value for that metric (if it thinks the home team's score will be at least that of the away team's, it bets that the home team will win, etc.), and the model's wealth is then updated based on whether the bet would have paid out (in case of a tie or push, the model's bet is refunded). Following these simulations, a file `wealth_plots.png` is saved to the repository's root directory, containing visualizations of the model's wealth throughout its time betting on each metric.


### [schedule_formatting.py](schedule_formatting.py)


This file implements functions that are used to combine schedule and fantasy ranking data into a single polars DataFrame. The functions work as follows:

* `add_roster` takes a single NFL match (given by a row of the schedules DataFrame created in [data_cleaning.py](data_cleaning.py)) and adds the fantasy rankings of active players in the positions specified by the `POSITION_AMOUNTS` variable, in the form of new columns.
* `add_home_and_away` takes an entire DataFrame of NFL match schedules, and applies the `add_roster` function to each row, for both the home team and away team.
* `get_all_schedules` applies the `add_home_and_away` function to every match within the training seasons specified by the global variable in [model.py](model.py), and saves the resulting DataFrame as `schedules.csv`, to save time in future calls of the function. Running this for the first time will take a large amount of time (possibly more than 10 minutes).


### [testing.py](testing.py)


Running this file or calling its main method tests the functions implemented in [schedule_formatting.py](schedule_formatting.py) and [data_cleaning.py](data_cleaning.py), and saves a file `model_fitting.png` to the repository's root directory. This image contains visualizations of the model's profitability on training and testing data when betting on different metrics, when the model has trained on different numbers of epochs. This can expose overfitting of the model.


## Instructions for Use


To utilize this repository, first make sure you have all the specified required libraries installed in your environment. Then, running the [main.py](main.py) file with the command


```
python3 main.py
```


in the root directory of the repository will call the main methods within [model_feature_importance.py](model_feature_importance.py), [model_profitability.py](model_profitability.py), and [testing.py](testing.py), providing the user with the data visualizations mentioned in the file descriptions section, and give a csv file with seven-number summaries of the numeric features used by an NFLGamePredictor object. 


**Note: running the main file for the first time will take a while (upwards of <ins>10</ins> minutes)**


## Thank You for Viewing my Repository

Feel free to make any contributions you see fit, or fix any bugs that I have unknowingly made.
