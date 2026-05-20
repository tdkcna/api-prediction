import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================
# 1. Load data
# ==========================
df = pd.read_csv("morocco_voyages_2025.csv")


# ==========================
# 2. Convert hour
# "12:00" -> 12
# ==========================
df["heure_depart"] = df["heure_depart"].str.split(":").str[0].astype(int)


# ==========================
# 3. Split X / y
# ==========================
X = df.drop("target_passengers", axis=1)
y = df["target_passengers"]


# ==========================
# 4. Define feature types
# ==========================
cat_cols = [
    "ville_depart",
    "ville_arrivee",
    "jour_semaine",
    "saison",
    "periode_speciale",
    "compagnie_id"
]

num_cols = [
    "heure_depart",
    "mois",
    "est_weekend",
    "capacite_car"
]


# ==========================
# 5. Preprocessing
# ==========================
preprocessor = ColumnTransformer([
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        cat_cols
    ),
    (
        "num",
        "passthrough",
        num_cols
    )
])


# ==========================
# 6. Model
# ==========================
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)


# ==========================
# 7. Pipeline
# ==========================
pipeline = Pipeline([
    ("prep", preprocessor),
    ("model", model)
])


# ==========================
# 8. Train/Test
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================
# 9. Train
# ==========================
pipeline.fit(X_train, y_train)


# ==========================
# 10. Evaluate
# ==========================
preds = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("MAE:", round(mae, 2))
print("R2 :", round(r2, 3))


# ==========================
# 11. Save
# ==========================
joblib.dump(
    pipeline,
    "passenger_model.pkl"
)

print("saved -> passenger_model.pkl")