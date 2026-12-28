import os
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import NullPool


class Base(DeclarativeBase):
    pass


# A pooled connection waits forever if the database stops answering; a new one obeys connect_timeout.
engine = create_engine(os.environ['DATABASE_URL'], poolclass=NullPool)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def get_db():
    with SessionLocal() as session:
        yield session
