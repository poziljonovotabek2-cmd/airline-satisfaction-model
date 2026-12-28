import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import joblib
import pandas as pd
import shap
from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from app.db import Base, engine, get_db
from app.models import SavedPrediction
from app.schemas import ExplainedPrediction, Passenger, Prediction

HERE = Path(__file__).parent
model = joblib.load(HERE / 'model.joblib')
encoder, classifier = model
explainer = shap.TreeExplainer(classifier)
ENCODED_FEATURES = [name.split('__')[1] for name in encoder.get_feature_names_out()]


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title='Airline passenger satisfaction', version='1.0.0', lifespan=lifespan)
# Stops other websites from reaching this local app through DNS rebinding.
# shortcut: local names only, add the public host name when deploying.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1'])
DB = Annotated[Session, Depends(get_db)]


@app.exception_handler(RequestValidationError)
def invalid_input(request, exc):
    # The default handler echoes the input, which crashes on NaN because JSON cannot represent it.
    return JSONResponse({'detail': [{key: error[key] for key in ('type', 'loc', 'msg')} for error in exc.errors()]}, 422)


@app.exception_handler(SQLAlchemyError)
def database_error(request, exc):
    # Log the driver's message only: the SQLAlchemy one also contains the passenger's data.
    logging.getLogger('uvicorn.error').error('Database error: %r', getattr(exc, 'orig', None) or type(exc))
    return JSONResponse({'detail': 'The database is unavailable. Try again later.'}, 503)


@app.get('/', include_in_schema=False)
def page():
    return FileResponse(HERE / 'index.html')


@app.get('/health')
def health(db: DB):
    db.execute(select(1))
    return {'status': 'ok'}


def top_reasons(row):
    # A positive SHAP value pushes the model towards its second class, 'satisfied'.
    pushes = pd.Series(explainer.shap_values(encoder.transform(row))[0], ENCODED_FEATURES)
    strongest = pushes.sort_values(key=abs, ascending=False).head(3)
    return [{'feature': name, 'effect': 'raised' if push > 0 else 'lowered'} for name, push in strongest.items()]


@app.post('/predict', response_model=ExplainedPrediction)
def predict(passenger: Passenger, db: DB):
    data = passenger.model_dump(by_alias=True)
    # The float cast turns a missing arrival delay into NaN, which the model was trained to handle.
    row = pd.DataFrame([data]).astype({'arrival_delay_in_minutes': float})
    probabilities = model.predict_proba(row)[0]
    best = probabilities.argmax()
    reasons = top_reasons(row)
    saved = SavedPrediction(passenger=data, satisfaction=model.classes_[best], probability=float(probabilities[best]))
    db.add(saved)
    db.commit()
    saved.reasons = reasons  # returned but not stored
    return saved


@app.get('/predictions', response_model=list[Prediction])
def predictions(db: DB):
    return db.scalars(select(SavedPrediction).order_by(SavedPrediction.id.desc()).limit(20)).all()
