import pandas as pd
from src.data_processing import preprocess


def test_preprocess_returns_copy():
    df = pd.DataFrame({"a": [1, 2, 3]})
    out = preprocess(df)
    assert out.equals(df)
    assert out is not df
