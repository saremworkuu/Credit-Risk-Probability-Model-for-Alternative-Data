import pandas as pd
from src.data_processing import extract_time_features

def test_extract_time_features_returns_expected_columns():
    """Test that our feature engineering function returns expected columns."""
    df = pd.DataFrame({
        'TransactionStartTime': ['2026-05-28 10:30:00']
    })
    
    result = extract_time_features(df)
    
    expected_cols = ['TransactionStartTime', 'Hour', 'Day', 'Month', 'Year']
    for col in expected_cols:
        assert col in result.columns

def test_extract_time_features_logic():
    """Test if hour, day, month, year logic extracts correct integer values."""
    df = pd.DataFrame({'TransactionStartTime': ['2026-05-28 14:30:00']})
    result = extract_time_features(df)
    
    assert result['Hour'].iloc[0] == 14
    assert result['Day'].iloc[0] == 28
    assert result['Month'].iloc[0] == 5
    assert result['Year'].iloc[0] == 2026