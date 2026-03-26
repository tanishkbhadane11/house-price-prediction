# generate_pkl.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# Load data
housing = pd.read_csv("housing_with_headers.csv")

# Stratified split
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing['CHAS']):
    strat_train_set = housing.loc[train_index]

# Prepare features
housing_data = strat_train_set.drop("MEDV", axis=1)
housing_labels = strat_train_set["MEDV"].copy()

# Add custom feature
housing_data["TPM"] = housing_data["TAX"] / housing_data["RM"]

# Build pipeline
my_pipeline = Pipeline([
    ('Imputer', SimpleImputer(strategy="median")),
    ('std_scaler', StandardScaler())
])

# Transform and train
housing_num_tr = my_pipeline.fit_transform(housing_data)
model = RandomForestRegressor()
model.fit(housing_num_tr, housing_labels)

# Save both as pkl
with open("Dragon_pipeline.pkl", "wb") as f:
    pickle.dump(my_pipeline, f)

with open("Dragon_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Dragon_pipeline.pkl and Dragon_model.pkl saved successfully!")
