import pandas as pd


def predict(model, X: pd.DataFrame):
    Xp = X.copy()
    return model.predict(Xp)
