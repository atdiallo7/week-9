import pickle

import streamlit as st

from apputil import *

ROAST_ORDER = ["Light", "Medium-Light", "Medium", "Medium-Dark", "Dark"]


@st.cache_resource
def load_model(path="model.pickle"):
    '''Load the GroupEstimate model saved by train.py.'''
    with open(path, "rb") as file:
        return pickle.load(file)


st.write(
'''
# Week 9: Coffee Price Estimator

Pick where a coffee was roasted and its roast type to get a typical
(median) price per 100 grams, from a `GroupEstimate` model "trained" on the
[coffee review data](https://raw.githubusercontent.com/leontoddjohnson/datasets/refs/heads/main/data/coffee_analysis.csv).
''')

model = load_model()

countries = sorted(model.default_estimates_)
roasts = sorted({roast for _, roast in model.group_estimates_},
                key=lambda r: ROAST_ORDER.index(r) if r in ROAST_ORDER
                else len(ROAST_ORDER))

col1, col2 = st.columns(2)
country = col1.selectbox("Roaster's country", countries,
                         index=countries.index("United States"))
roast = col2.selectbox("Roast", roasts, index=roasts.index("Medium-Light"))

price = model.predict([[country, roast]])[0]

st.metric("Estimated price per 100g", f"${price:,.2f}")

if (country, roast) in model.group_estimates_:
    st.caption(f"Median price of {roast} roasts from {country} in the data.")
else:
    st.caption(f"No {roast} roasts from {country} in the data, so this is "
               f"the median price for all roasts from {country}.")
