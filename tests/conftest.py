import os
os.environ['DATABASE_URL'] = 'sqlite://'

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from app.db import get_db
from app.main import app


def use_database(engine):
    sessions = sessionmaker(engine, expire_on_commit=False)

    def override():
        with sessions() as session:
            yield session

    app.dependency_overrides[get_db] = override


@pytest.fixture
def engine():
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    yield engine
    engine.dispose()


@pytest.fixture
def client(engine, monkeypatch):
    monkeypatch.setattr('app.main.engine', engine)
    use_database(engine)
    with TestClient(app, base_url='http://localhost') as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def database_down(client):
    # Nothing listens on port 1, so the real driver raises its real connection error.
    use_database(create_engine('postgresql+psycopg://someone:secret@127.0.0.1:1/airline'))
