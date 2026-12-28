from datetime import datetime
from sqlalchemy import JSON, CheckConstraint, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from app.db import Base


class SavedPrediction(Base):
    __tablename__ = 'predictions'
    __table_args__ = (CheckConstraint('probability >= 0 AND probability <= 1'),)
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    passenger: Mapped[dict] = mapped_column(JSON().with_variant(JSONB(), 'postgresql'))
    satisfaction: Mapped[str]
    probability: Mapped[float]
