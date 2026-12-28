# Airline Passenger Satisfaction

Predicts whether an airline passenger is **satisfied** or **neutral or dissatisfied** from their flight details and survey ratings. One scikit-learn pipeline (ordinal encoding and `HistGradientBoostingClassifier`) contains all the preprocessing and is served by FastAPI with a small web page.

![The web page: flight details and seat-shaped ratings on the left, and on the right a result card with the verdict, its probability and the three strongest reasons](docs/screenshot.png)

| File | Purpose |
|---|---|
| `train.py` | Trains the pipeline; writes `app/model.joblib` and `metrics.json` |
| `app/schemas.py` | Feature list and input validation, shared by training and the API |
| `app/main.py`, `app/index.html` | API and web page |
| `app/db.py`, `app/models.py` | Database connection and the `predictions` table |
| `compose.yaml` | Runs the web app with PostgreSQL |
| `notebooks/train_colab.ipynb` | Optional XGBoost experiment for a Colab T4 GPU |
| `tests/` | API, validation, model and training tests |

## Run

The trained model (376 KB) is a regular file in the repository, so no training is needed. Git LFS holds only an old 340 MB model that the app does not use; set `GIT_LFS_SKIP_SMUDGE=1` when cloning to skip that download.

With Docker Compose:

```bash
cp -n .env.example .env    # keeps an existing .env; set POSTGRES_PASSWORD in it, letters and digits only
docker network inspect docker_pg_network >/dev/null 2>&1 || docker network create docker_pg_network
docker-compose up -d
```

Open http://localhost:8010 for the web page or http://localhost:8010/docs for the API documentation. The second command creates the network shared with pgAdmin if it does not exist yet.

After changing the code, rebuild the web app:

```bash
docker-compose build web && docker-compose rm -sf web && docker-compose up -d web
```

Removing the old container first avoids the `KeyError: 'ContainerConfig'` crash that docker-compose 1.29.2 has when it recreates a container. If you have the newer Compose plugin, write `docker compose` instead of `docker-compose`. Predictions are kept in the named volume `pgdata`, so they survive a rebuild.

The app creates its table when it starts, so the database must be running first; otherwise the app exits. Compose waits for the database and restarts the app if needed. PostgreSQL sets the password only when its data volume is first created, so changing it in `.env` later does not change it in the database.

To run the app outside Docker with Python 3.13, start only the database and give the app its address:

```bash
docker-compose up -d db
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL='postgresql+psycopg://airline:YOUR_PASSWORD@localhost:5434/airline?connect_timeout=5'
uvicorn app.main:app    # http://localhost:8000
```

## API

| Request | Result |
|---|---|
| `POST /predict` | Predicts, saves the prediction and returns it |
| `GET /predictions` | The newest 20 saved predictions, newest first |
| `GET /health` | `{"status":"ok"}` when the database answers |

All three return 503 when the database is unavailable. A prediction that could not be saved is not returned.

```bash
curl http://localhost:8010/predict -H 'Content-Type: application/json' -d '{
  "gender": "Female", "customer_type": "Loyal Customer", "age": 45,
  "type_of_travel": "Business travel", "class": "Business", "flight_distance": 2000,
  "inflight_wifi_service": 5, "departure_arrival_time_convenient": 4, "ease_of_online_booking": 4,
  "gate_location": 4, "food_and_drink": 4, "online_boarding": 5, "seat_comfort": 5,
  "inflight_entertainment": 5, "on_board_service": 5, "leg_room_service": 4, "baggage_handling": 5,
  "checkin_service": 4, "inflight_service": 5, "cleanliness": 5,
  "departure_delay_in_minutes": 0, "arrival_delay_in_minutes": 0
}'
```

The response holds `id`, `created_at`, the `passenger` you sent, `satisfaction`, the `probability` of that predicted class, and `reasons`: the three inputs that moved the model most, strongest first, and whether each raised or lowered the chance of "satisfied". Reasons come from [SHAP](https://shap.readthedocs.io) values and are not stored, so `GET /predictions` does not return them. `arrival_delay_in_minutes` may be omitted. Invalid input returns 422 with the reason for each field; a body that cannot be read at all returns 400.

Numbers must be JSON integers: send `44`, not `44.0`, although the dataset's CSV writes arrival delays as `44.0`.

## See the data in pgAdmin

pgAdmin must run in a container on the Docker network `docker_pg_network`. Choose **Register > Server** and enter:

| Field | Value |
|---|---|
| Host | `airline_db` |
| Port | `5432` |
| Maintenance database | `airline` |
| Username | `airline` |
| Password | `POSTGRES_PASSWORD` from `.env` |

The rows are in **airline > Schemas > public > Tables > predictions**. A pgAdmin installed directly on the computer connects to `localhost`, port `5434`, instead.

## Train

The data is [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) on Kaggle. It is not included here because its redistribution terms are unclear.

```bash
curl -L -o airline.zip https://www.kaggle.com/api/v1/datasets/download/teejmahal20/airline-passenger-satisfaction
unzip airline.zip -d data
python train.py data    # in the .venv created under Run
```

Results on the dataset's own test file (25,976 passengers, not used in training), from `metrics.json`:

| Metric | Value |
|---|---|
| Accuracy | 0.9637 |
| ROC AUC | 0.9950 |
| F1, satisfied | 0.9580 |
| Accuracy when always guessing the majority class | 0.5610 |

Accuracy is 0.9630 for women and 0.9645 for men, and between 0.9567 (age 0-24) and 0.9705 (age 45-64) across age bands.

### GPU experiment in Colab

`notebooks/train_colab.ipynb` tunes XGBoost on a T4 GPU and compares it with the model above. In [Google Colab](https://colab.research.google.com), choose **File > Upload notebook**, then **Runtime > Run all**. It downloads the data itself and ends by downloading the fitted pipeline and its metrics. The API does not use that model.

Result of the run on 28 December 2026 (30 configurations, 3-fold cross-validation, scored once on the test file), from `notebooks/xgboost_metrics.json`:

| Model | Accuracy | ROC AUC |
|---|---|---|
| scikit-learn, used by the app | 0.9637 | 0.9950 |
| XGBoost, tuned on a T4 | 0.9645 | 0.9956 |

XGBoost got 20 more of the 25,976 passengers right, which is within chance (exact McNemar test, p = 0.27, run separately and not part of the notebook), so the app keeps the smaller scikit-learn model.

## Test

```bash
pytest    # in the .venv created under Run
```

The tests use an in-memory SQLite database. GitHub Actions runs them, builds the image, and saves and lists a prediction in a real PostgreSQL on pushes to `main` and on pull requests.

## Limitations

- Most inputs are the passenger's own ratings from the same survey, so this describes survey answers; it does not forecast satisfaction before a flight.
- The dataset page does not name the airline or say when the survey was made. Results may not carry over to other airlines.
- A rating of 0 is documented as "not applicable" only for inflight wifi. Other ratings also contain 0, but its meaning there is not documented. The model treats 0 as the lowest number on the scale.
- The reasons explain the model, not what caused a passenger's opinion. Inputs that vary together, such as wifi and online booking, can share or swap credit.
- Gender and age are model inputs. Accuracy by group is reported above, but no wider fairness review was done.
- Values outside the training range (age 7-85, distance 31-4983, departure delay up to 1592, arrival delay up to 1584) are accepted but are extrapolation.
- The API has no login or rate limiting: anyone who can reach it can read the saved predictions. Compose publishes it on localhost only; keep it that way. The app also refuses host names other than `localhost` and `127.0.0.1` (see `app/main.py`).
- Every prediction is stored with the passenger's answers, including age and gender. The app never deletes them.
- Load `.joblib` files only from sources you trust: loading one can execute code. Use the scikit-learn version in `requirements.txt`.

## Old model

`airline_passanger_satisfaction.joblib` is the project's first model, a Random Forest saved with scikit-learn 1.8.0 and kept in Git LFS. It does not load with the scikit-learn 1.10.0 used here, and the label encoders it needs were never saved. Nothing in this project uses it.

## License

[Apache License 2.0](LICENSE). It covers this repository's code and models, not the Kaggle dataset, which has its own terms.
