import pandas as pd
from src.preprocess import simple_features, rolling_features, build_X_y

def test_simple_features_basic():
    df = pd.DataFrame({
        "engine_rpm": [1000, 2000],
        "oil_temp": [90.0, 95.0],
        "vibration": [0.01, 0.02],
        "altitude": [30000, 31000],
        "timestamp": [0, 10],
        "flight_id": [1, 1],
        "failure": [0, 1]
    })
    out = simple_features(df)
    assert "rpm_oil_ratio" in out.columns
    assert "vib_times_temp" in out.columns
    # basic sanity checks
    assert out.loc[0, "rpm_oil_ratio"] == out.loc[0, "engine_rpm"] / out.loc[0, "oil_temp"]

def test_rolling_features_windowed():
    # Two flights with ordered timestamps to verify rolling window behavior
    df = pd.DataFrame({
        "flight_id": [1, 1, 1, 2, 2],
        "timestamp": [0, 1, 2, 0, 1],
        "engine_rpm": [100, 110, 120, 200, 210],
        "oil_temp": [80, 81, 82, 70, 71],
        "vibration": [0.01, 0.02, 0.03, 0.05, 0.06],
        "altitude": [30000, 30010, 30020, 31000, 31010],
        "failure": [0, 0, 1, 0, 1]
    })
    # Use roll_window=2 to make numbers easy to check
    rolled = rolling_features(df, roll_window=2)
    # For flight 1, engine_rpm rolling mean window=2 should be:
    # index 0 -> mean(100) = 100
    # index 1 -> mean(100,110) = 105
    # index 2 -> mean(110,120) = 115
    # locate rows for flight 1 in timestamp order
    f1 = rolled[rolled["flight_id"] == 1].sort_values("timestamp")
    assert f1.iloc[0]["engine_rpm_roll_mean_2"] == 100
    assert f1.iloc[1]["engine_rpm_roll_mean_2"] == 105
    assert f1.iloc[2]["engine_rpm_roll_mean_2"] == 115

    # diffs: second row diff = 110 - 100 = 10
    assert f1.iloc[1]["engine_rpm_diff"] == 10
    assert f1.iloc[0]["engine_rpm_diff"] == 0  # first row diff filled with 0

def test_build_X_y_includes_rolling_columns():
    df = pd.DataFrame({
        "flight_id": [1, 1],
        "timestamp": [0, 1],
        "engine_rpm": [100, 110],
        "oil_temp": [80, 81],
        "vibration": [0.01, 0.02],
        "altitude": [30000, 30010],
        "failure": [0, 1]
    })
    X, y = build_X_y(df, roll_window=2)
    # check that rolling feature columns exist
    expected_cols = [
        "engine_rpm_roll_mean_2",
        "engine_rpm_roll_std_2",
        "engine_rpm_diff",
        "engine_rpm_pct_change",
        "oil_temp_roll_mean_2",
        "oil_temp_roll_std_2",
        "oil_temp_diff",
        "oil_temp_pct_change",
        "vibration_roll_mean_2",
        "vibration_roll_std_2",
        "vibration_diff",
        "vibration_pct_change",
        "records_so_far",
    ]
    for c in expected_cols:
        assert c in X.columns
    assert len(X) == len(y)