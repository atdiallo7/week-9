'''
"Train" a GroupEstimate model to predict a coffee's price per 100g from its
roaster's country and roast type, and save it as model.pickle.
'''

import pickle

import pandas as pd

from apputil import GroupEstimate

COFFEE_URL = ("https://raw.githubusercontent.com/leontoddjohnson/datasets/"
              "refs/heads/main/data/coffee_analysis.csv")
FEATURES = ["loc_country", "roast"]
TARGET = "100g_USD"

if __name__ == "__main__":
    coffee = pd.read_csv(COFFEE_URL)

    # Prices are very skewed (median about $6, max over $130), so the median
    # is a more typical value than the mean. Unseen country/roast pairs fall
    # back to the median price for the country alone.
    model = GroupEstimate(estimate="median")
    model.fit(coffee[FEATURES], coffee[TARGET],
              default_category="loc_country")

    with open("model.pickle", "wb") as file:
        pickle.dump(model, file)
