import pandas as pd
import pytest
from app.main import classifier, encoder, explainer, model
from app.models import SavedPrediction
from app.schemas import FEATURES

RATINGS = FEATURES[6:20]
HAPPY = {
    'gender': 'Female', 'customer_type': 'Loyal Customer', 'age': 45, 'type_of_travel': 'Business travel',
    'class': 'Business', 'flight_distance': 2000, **dict.fromkeys(RATINGS, 5),
    'departure_delay_in_minutes': 0, 'arrival_delay_in_minutes': 0,
}
UNHAPPY = {**HAPPY, 'type_of_travel': 'Personal Travel', 'class': 'Eco', **dict.fromkeys(RATINGS, 2),
           'departure_delay_in_minutes': 90, 'arrival_delay_in_minutes': 95}


def test_health_and_page(client):
    assert client.get('/health').json() == {'status': 'ok'}
    page = client.get('/')
    assert page.headers['content-type'].startswith('text/html')
    for name in FEATURES:
        assert f'name="{name}"' in page.text


def test_model_and_api_use_the_same_features():
    assert list(model.feature_names_in_) == FEATURES


@pytest.mark.parametrize('passenger, expected', [(HAPPY, 'satisfied'), (UNHAPPY, 'neutral or dissatisfied')])
def test_prediction_matches_pipeline(client, passenger, expected):
    response = client.post('/predict', json=passenger)
    assert response.status_code == 200
    row = pd.DataFrame([passenger])
    saved = response.json()
    assert saved.keys() == {'id', 'created_at', 'passenger', 'satisfaction', 'probability', 'reasons'}
    assert saved['passenger'] == passenger
    assert (saved['satisfaction'], saved['probability']) == (expected, model.predict_proba(row).max())
    assert model.predict(row)[0] == expected


@pytest.mark.parametrize('change', [{}, {'arrival_delay_in_minutes': None}])
def test_reasons_are_the_strongest_pushes(client, change):
    passenger = {**UNHAPPY, **change}
    encoded = encoder.transform(pd.DataFrame([passenger]).astype({'arrival_delay_in_minutes': float}))
    pushes = explainer.shap_values(encoded)[0]
    # The pushes explain the whole prediction: with the base value they add up to the model's own score.
    assert pushes.sum() + explainer.expected_value[0] == pytest.approx(classifier.decision_function(encoded)[0])

    reasons = client.post('/predict', json=passenger).json()['reasons']
    strongest = sorted(zip(encoder.get_feature_names_out(), pushes), key=lambda item: -abs(item[1]))[:3]
    assert reasons == [{'feature': name.split('__')[1], 'effect': 'raised' if push > 0 else 'lowered'}
                       for name, push in strongest]
    assert {'feature': 'type_of_travel', 'effect': 'lowered'} in reasons
    assert 'reasons' not in client.get('/predictions').json()[0]


def test_arrival_delay_is_optional(client):
    missing = {k: v for k, v in HAPPY.items() if k != 'arrival_delay_in_minutes'}
    omitted = client.post('/predict', json=missing)
    null = client.post('/predict', json={**HAPPY, 'arrival_delay_in_minutes': None})
    assert omitted.status_code == null.status_code == 200
    rows = pd.DataFrame([{**HAPPY, 'arrival_delay_in_minutes': delay} for delay in (float('nan'), 0)])
    unknown, zero = model.predict_proba(rows).max(axis=1)
    assert unknown != zero
    assert omitted.json()['probability'] == null.json()['probability'] == unknown
    assert omitted.json()['passenger']['arrival_delay_in_minutes'] is None


@pytest.mark.parametrize('change', [
    {'gender': 'female'}, {'customer_type': 'Loyal customer'}, {'type_of_travel': ''}, {'class': 'First'},
    {'age': -1}, {'age': 121}, {'age': '45'}, {'age': None}, {'flight_distance': -1}, {'flight_distance': 10**400},
    {'seat_comfort': 6}, {'seat_comfort': -1}, {'seat_comfort': 3.5}, {'seat_comfort': True},
    {'baggage_handling': 0}, {'departure_delay_in_minutes': -1}, {'arrival_delay_in_minutes': -1},
    {'unknown': 1},
])
def test_invalid_input_is_rejected(client, change):
    assert client.post('/predict', json={**HAPPY, **change}).status_code == 422


@pytest.mark.parametrize('name', [name for name in FEATURES if name != 'arrival_delay_in_minutes'])
def test_other_fields_are_required(client, name):
    response = client.post('/predict', json={k: v for k, v in HAPPY.items() if k != name})
    assert response.status_code == 422
    assert response.json()['detail'][0]['loc'] == ['body', name]


@pytest.mark.parametrize('body', ['{"age": NaN}', '{"age": 1e999}', 'not json', '[]', ''])
def test_malformed_body_is_rejected(client, body):
    response = client.post('/predict', content=body, headers={'Content-Type': 'application/json'})
    assert response.status_code == 422
    assert response.json()['detail'][0]['msg']


def test_newest_20_predictions_are_listed(client):
    assert client.get('/predictions').json() == []
    saved = [client.post('/predict', json={**HAPPY, 'age': age}).json() for age in range(20, 41)]
    for prediction in saved:
        del prediction['reasons']  # not stored, so not listed
    assert client.get('/predictions').json() == saved[:0:-1]


def test_rejected_input_is_not_saved(client):
    client.post('/predict', json={**HAPPY, 'age': -1})
    assert client.get('/predictions').json() == []


@pytest.mark.parametrize('method, path, body', [
    ('GET', '/health', None), ('GET', '/predictions', None), ('POST', '/predict', HAPPY),
])
def test_database_down_returns_503_without_details(client, database_down, method, path, body):
    response = client.request(method, path, json=body)
    assert response.status_code == 503
    assert response.json() == {'detail': 'The database is unavailable. Try again later.'}


def test_failed_save_is_not_reported_as_saved(client, engine):
    SavedPrediction.__table__.drop(engine)
    response = client.post('/predict', json=HAPPY)
    assert response.status_code == 503
    assert response.json().keys() == {'detail'}


def test_other_host_names_are_rejected(client):
    assert client.get('/predictions', headers={'Host': 'evil.example'}).status_code == 400
