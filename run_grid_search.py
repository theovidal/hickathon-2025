from datetime import datetime
import json

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.model_selection import ParameterGrid, KFold
from sklearn.metrics import r2_score
import gc

from sklearn.model_selection import train_test_split

import logging

# %% Hyperparameters and constants

param_grid = {
    'depth': [6, 8, 9, 10], 
    'learning_rate': [0.03, 0.05, 0.1, 0.3],
    'l2_leaf_reg': [1, 2, 3, 4, 5],
    'iterations': [100, 500, 1000, 1500],
    'rsm': [0.6, 0.8, 1.0]
}
sample_size = 250000 # Sample size for grid search
print(f"Grid search will evaluate {len(ParameterGrid(param_grid))} combinations.")

# %% Logging setup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('')
logger = logging.getLogger(__name__)
f_handler = logging.FileHandler(f'run.log')
f_handler.setLevel(logging.INFO)  # Set handler level to INFO
f_handler.setFormatter(logging.Formatter('%(message)s'))
logger.addHandler(f_handler)

# %% Data parsing and preprocessing

def parse_dataset(df_source):
    # CNT is the country code, could be useful eventually
    # Student IDs should be dropped, it would induce bias
    df = df_source.drop(columns=[
        "ID", "STRATUM", "ADMINMODE", "Year", # Form-related
        "CNT", "CNTSCHID", "CNTSTUID", "CYC", "NatCen", "OECD", "SUBNATIO", # Country-related
        "Option_CT", "Option_FL", "Option_ICTQ", "Option_WBQ",
        "math_q1_average_score",
        "math_q2_average_score",
        "math_q3_average_score",
        "math_q4_average_score",
        "math_q5_average_score",
        "math_q6_average_score",
        "math_q7_average_score",
        "math_q8_average_score",
        "math_q9_average_score",
        "math_q10_average_score",
        "math_q11_average_score",
        "math_q12_average_score",
        "math_q13_average_score",
        "math_q14_average_score",
        "math_q15_average_score",
        "math_q16_average_score",
        "math_q17_average_score",
        "math_q18_average_score",
        "math_q19_average_score",
        "math_q20_average_score",
        "math_q21_average_score",
        "math_q1_total_timing",
        "math_q2_total_timing",
        "math_q3_total_timing",
        "math_q4_total_timing",
        "math_q5_total_timing",
        "math_q6_total_timing",
        "math_q7_total_timing",
        "math_q8_total_timing",
        "math_q9_total_timing",
        "math_q10_total_timing",
        "math_q11_total_timing",
        "math_q12_total_timing",
        "math_q13_total_timing",
        "math_q14_total_timing",
        "math_q15_total_timing",
        "math_q16_total_timing",
        "math_q17_total_timing",
        "math_q18_total_timing",
        "math_q19_total_timing",
        "math_q20_total_timing",
        "math_q21_total_timing",
    ])
    
    # subjects = {
    #     "reading": 15,
    #     # "math": 21,
    #     "science": 19
    # }

    # for subject, n_questions in subjects.items():
    #     for question in range(1, n_questions + 1):
    #         avg_score_col = f"{subject}_q{question}_average_score"
    #         total_timing_col = f"{subject}_q{question}_total_timing"
            
    #         # Not responded questions: set score to 0
    #         null_index = df[avg_score_col].isnull()
    #         df.loc[null_index, avg_score_col] = 0.0
    #         df.loc[null_index, total_timing_col] = 0.0

    #         # Responded questions with missing timing: set timing to mean timing
    #         null_timing_index = df[total_timing_col].isnull()
    #         df.loc[null_timing_index, total_timing_col] = df.loc[df[total_timing_col].notnull(), total_timing_col].mean()

    return df

df_all = pd.read_csv('./X_train.csv')
y = pd.read_csv('./y_train.csv')
# Rename first column to "ID"
df_all.rename(columns={df_all.columns[0]: "ID"}, inplace=True)
y.rename(columns={y.columns[0]: "ID"}, inplace=True)

df_all = df_all.merge(y, on="ID")
df_train = parse_dataset(df_all)

x_train, x_val, y_train, y_val = train_test_split(
    df_train.drop(columns=["MathScore"]),
    df_train["MathScore"],  # Normalize by number of questions answered
    test_size=0.10,
    random_state=datetime.now().microsecond
)

# %% Grid search with memory management
def manual_grid_search(X_train, y_train, param_grid, n_splits=2):
    best_score = float('-inf')
    best_params = None
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=datetime.now().microsecond)
    
    for params in ParameterGrid(param_grid):
        fold_scores = []
        
        # Cross-validation loop
        for _, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_val = y_train.iloc[val_idx]
            
            model = CatBoostRegressor(
                **params,
                task_type="CPU",
                thread_count=-1
            )
            
            model.fit(X_fold_train, y_fold_train, verbose=False)
            y_pred = model.predict(X_fold_val).clip(min=0)
            score = r2_score(y_fold_val, y_pred)
            fold_scores.append(score)
            
            # Clean up
            del model
            gc.collect()

        mean_score = np.mean(fold_scores)
        logger.info(f"{params}|{mean_score}")
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params, best_score

X_sample = x_train.sample(n=min(sample_size, len(x_train)))
y_sample = y_train.loc[X_sample.index]

logger.info('Starting manual grid search...')

best_params, best_score = manual_grid_search(
    X_sample, y_sample, param_grid, n_splits=5
)

with open("models/catboost_best_params.json", "w") as f:
    json.dump(best_params, f)

logger.info('--- Manual Grid Search Results ---')
logger.info(f"Best parameters: {best_params} with score: {best_score}")

# 3. Train final model with best parameters on full dataset
final_model = CatBoostRegressor(
    **best_params,
    # task_type="GPU", # Disabled because rsm parameter isn't compatible with GPU
    thread_count=-1
)
final_model.fit(x_train, y_train, verbose=False)
final_model.save_model("models/catboost_model.cbm")

logger.info('Final model trained and saved.')
