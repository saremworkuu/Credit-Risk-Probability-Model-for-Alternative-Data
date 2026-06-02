from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from .data_processing import preprocess


def train(X: pd.DataFrame, y: pd.Series):
    Xp = preprocess(X)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(Xp, y)
    return model


if __name__ == "__main__":
    print("Training placeholder")
