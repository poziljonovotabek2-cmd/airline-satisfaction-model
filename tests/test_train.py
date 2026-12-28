import joblib
import pandas as pd
import train
from app.schemas import FEATURES
from test_api import HAPPY, UNHAPPY

HEADERS = [
    'Gender', 'Customer Type', 'Age', 'Type of Travel', 'Class', 'Flight Distance', 'Inflight wifi service',
    'Departure/Arrival time convenient', 'Ease of Online booking', 'Gate location', 'Food and drink',
    'Online boarding', 'Seat comfort', 'Inflight entertainment', 'On-board service', 'Leg room service',
    'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness', 'Departure Delay in Minutes',
    'Arrival Delay in Minutes',
]


def test_training_writes_model_and_metrics(tmp_path, monkeypatch):
    (tmp_path / 'app').mkdir()
    monkeypatch.setattr(train, 'ROOT', tmp_path)
    data = pd.DataFrame([HAPPY, UNHAPPY, {**HAPPY, 'arrival_delay_in_minutes': None}] * 10)
    data.columns = HEADERS
    data['satisfaction'] = ['satisfied', 'neutral or dissatisfied', 'satisfied'] * 10
    for name in ('train.csv', 'test.csv'):
        data.to_csv(tmp_path / name)

    train.main(tmp_path)

    assert (tmp_path / 'metrics.json').exists()
    assert list(joblib.load(tmp_path / 'app' / 'model.joblib').feature_names_in_) == FEATURES
