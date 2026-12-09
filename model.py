import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import ast
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

os.makedirs("C:/joblib_temp", exist_ok=True)
os.environ["JOBLIB_TEMP_FOLDER"] = "C:/joblib_temp"



df = pd.read_csv("movies_metadata.csv", low_memory=False)


df = df[[
    "title", "budget", "revenue", "popularity", "vote_count",
    "vote_average", "runtime", "release_date",
    "genres", "original_language", "belongs_to_collection"
]].copy()


for col in [
    "budget", "revenue", "popularity", "vote_count",
    "vote_average", "runtime"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


df["release_date"] = pd.to_datetime(
    df["release_date"], errors="coerce"
)

df["year"] = df["release_date"].dt.year
df["month"] = df["release_date"].dt.month


df["collection"] = df["belongs_to_collection"].notna().astype(int)


def extract_names(value):
    try:
        return "|".join(
            g["name"] for g in ast.literal_eval(value)
        )
    except (ValueError, SyntaxError, TypeError, KeyError):
        return ""


df["genres"] = df["genres"].apply(extract_names)


genre_df = df["genres"].str.get_dummies(sep="|")
genre_df = genre_df.add_prefix("genre_")


language_df = pd.get_dummies(
    df["original_language"].fillna("unknown"),
    prefix="lang",
    dtype=int
)


df = pd.concat([
    df,
    genre_df,
    language_df
], axis=1)


df = df.drop(columns=[
    "release_date",
    "belongs_to_collection",
    "genres",
    "original_language"
])


df = df.dropna()


df = df[
    (df["budget"] >= 1000) &
    (df["revenue"] >= 1000) &
    (df["popularity"] > 0) &
    (df["vote_count"] > 0) &
    (df["runtime"] > 0)
]


df = df.reset_index(drop=True)

# print(df.head(20))
# print(df.shape)
# print(df.dtypes)
# print(df.describe())


main_cols = [
    "budget", "revenue", "popularity", "vote_count"
]

eda_cols = main_cols + ["vote_average"]


pairs = [
    ("vote_count", "revenue"),
    ("budget", "revenue"),
    ("popularity", "revenue"),
    ("popularity", "vote_count"),
    ("budget", "vote_count")
]

# df[eda_cols].hist(bins=50, figsize=(10, 8))
# plt.tight_layout()
# plt.show()


# sns.heatmap(
#     df[eda_cols].corr(),
#     annot=True,
#     cmap="coolwarm",
#     vmin=-1,
#     vmax=1
# )
# plt.show()


# for x, y in pairs:
#     sns.scatterplot(data=df, x=x, y=y)
#     plt.show()



df_log = df.copy()

for col in main_cols:
    df_log[col] = np.log1p(df[col])


# df_log[eda_cols].hist(bins=50, figsize=(10, 8))
# plt.tight_layout()
# plt.show()

# sns.heatmap(
#     df_log[eda_cols].corr(),
#     annot=True,
#     cmap="coolwarm",
#     vmin=-1,
#     vmax=1
# )
# plt.show()


# for x, y in pairs:
#     sns.scatterplot(data=df_log, x=x, y=y)
#     plt.show()


models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

common = [
    "vote_average",
    "runtime",
    "year",
    "month",
    "collection"
]

common += [
    col for col in df.columns
    if col.startswith(("genre_", "lang_"))
]


tasks = [
    (
        "Model 1",
        ["vote_count", "popularity", "budget"] + common,
        "revenue"
    ),

    (
        "Model 2",
        ["popularity", "budget", "revenue"] + common,
        "vote_count"
    )
]



# for task_name, x, y in tasks:
#     print(f"\n===== {task_name}: {y} =====")
#     print(f"Number of features: {len(x)}")
#
#     for name, data in [("Original", df), ("Log", df_log)]:
#         print(f"\n[{name}]")
#
#         X = data[x]
#         Y = data[y]
#
#         X_train, X_test, y_train, y_test = train_test_split(
#             X, Y,
#             test_size=0.2,
#             random_state=42
#         )
#
#         for model_name, model in models.items():
#             model.fit(X_train, y_train)
#             pred = model.predict(X_test)
#
#             if name == "Log":
#                 score = r2_score(
#                     np.expm1(y_test),
#                     np.expm1(pred)
#                 )
#             else:
#                 score = r2_score(y_test, pred)
#
#             print(f"{model_name}: R2 = {score:.4f}")


# param_grid = {
#     "n_estimators": [100, 200, 300],
#     "max_depth": [10, 20, None],
#     "min_samples_split": [2, 5, 10],
#     "min_samples_leaf": [1, 2, 4]
# }

# for task_name, x, y in tasks:

#     X = df[x]
#     Y = df[y]

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, Y,
#         test_size=0.2,
#         random_state=42
#     )

#     grid = GridSearchCV(
#         RandomForestRegressor(random_state=42),
#         param_grid,
#         cv=5,
#         scoring="r2",
#         n_jobs=-1,
#         verbose=1
#     )

#     grid.fit(X_train, y_train)

#     best_model = grid.best_estimator_
#     pred = best_model.predict(X_test)

#     print(f"\n===== {task_name} =====")
#     print("Best Parameters:", grid.best_params_)
#     print("CV R2:", grid.best_score_)
#     print("Test R2:", r2_score(y_test, pred))

final_models = {
    "revenue": RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=4,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    ),

    "vote_count": RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
}

for task_name, x, y in tasks:

    X = df[x]
    Y = df[y]

    model = final_models[y]
    model.fit(X, Y)

    joblib.dump(model, f"{y}_model.joblib")
    joblib.dump(x, f"{y}_features.joblib")

    print(f"{task_name}: 모델 저장 완료")


