# %% [code]
# %% [code]
# %% [code]
# %% [code]
# %% [code]
# %% [code]
# %% [code]
# %% [code]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T03:59:46.741564Z","iopub.execute_input":"2026-12-18T03:59:46.742394Z","iopub.status.idle":"2026-12-18T03:59:46.753484Z","shell.execute_reply.started":"2026-12-18T03:59:46.742356Z","shell.execute_reply":"2026-12-18T03:59:46.752256Z"}}
# Cell 1: Load data
import os

for dirname, _, filenames in os.walk("/kaggle/input"):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T04:00:10.649695Z","iopub.execute_input":"2026-12-18T04:00:10.650233Z","iopub.status.idle":"2026-12-18T04:00:17.055866Z","shell.execute_reply.started":"2026-12-18T04:00:10.650201Z","shell.execute_reply":"2026-12-18T04:00:17.050856Z"}}
import pandas as pd
import numpy as np

path = "/kaggle/input/competitions/playground-series-s6e12/"

train = pd.read_csv(path + "train.csv")
test = pd.read_csv(path + "test.csv")
sample = pd.read_csv(path + "sample_submission.csv")

print(train.shape, test.shape)
train.head()

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T04:00:28.033430Z","iopub.execute_input":"2026-12-18T04:00:28.033904Z","iopub.status.idle":"2026-12-18T04:00:28.116360Z","shell.execute_reply.started":"2026-12-18T04:00:28.033864Z","shell.execute_reply":"2026-12-18T04:00:28.115021Z"}}
# Cell 2: Look at the target
print(train["attrition"].value_counts())
print(train.dtypes.value_counts())

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T04:00:41.823763Z","iopub.execute_input":"2026-12-18T04:00:41.824118Z","iopub.status.idle":"2026-12-18T04:00:43.159859Z","shell.execute_reply.started":"2026-12-18T04:00:41.824091Z","shell.execute_reply":"2026-12-18T04:00:43.158724Z"}}
# Cell 3: Prepare the data

# Turn target into 0/1 (works whether it is Yes/No or 0/1)
y = train["attrition"].astype(str).str.lower().isin(["yes", "1", "true"]).astype(int)

# Features = everything except id and target
X = train.drop(columns=["id", "attrition"])
X_test = test.drop(columns=["id"])

# Convert text columns to "category" type (same categories in train and test)
cat_cols = X.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    all_values = pd.concat([X[col], X_test[col]]).astype("category").cat.categories
    X[col] = pd.Categorical(X[col], categories=all_values)
    X_test[col] = pd.Categorical(X_test[col], categories=all_values)

print("Text columns:", cat_cols)

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T04:00:57.875674Z","iopub.execute_input":"2026-12-18T04:00:57.875981Z","iopub.status.idle":"2026-12-18T04:01:25.089442Z","shell.execute_reply.started":"2026-12-18T04:00:57.875955Z","shell.execute_reply":"2026-12-18T04:01:25.088458Z"}}
# Cell 4: Split and train a first model

import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    random_state=42,
    verbose=-1,
)
model.fit(X_train, y_train)

valid_pred = model.predict_proba(X_valid)[:, 1]
print("Validation AUC:", roc_auc_score(y_valid, valid_pred))

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T04:02:13.194103Z","iopub.execute_input":"2026-12-18T04:02:13.195458Z","iopub.status.idle":"2026-12-18T04:02:43.752428Z","shell.execute_reply.started":"2026-12-18T04:02:13.195358Z","shell.execute_reply":"2026-12-18T04:02:43.751633Z"}}
# Cell 5: Retrain on all data and predict
model.fit(X, y)
test_pred = model.predict_proba(X_test)[:, 1]

# %% [code] {"execution":{"iopub.status.busy":"2026-12-18T04:03:03.492974Z","iopub.execute_input":"2026-12-18T04:03:03.493986Z","iopub.status.idle":"2026-12-18T04:03:04.360228Z","shell.execute_reply.started":"2026-12-18T04:03:03.493950Z","shell.execute_reply":"2026-12-18T04:03:04.359111Z"}}
# Cell 6: Create the submission file
submission = pd.DataFrame({"id": test["id"], "attrition": test_pred})
submission.to_csv("submission.csv", index=False)
submission.head()