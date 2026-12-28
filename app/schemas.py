from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field

Rating = Annotated[int, Field(ge=0, le=5)]
# Upper bounds only reject nonsense; training data stops at distance 4983 and delay 1592.
Minutes = Annotated[int, Field(ge=0, le=10_000)]


class Passenger(BaseModel):
    """Model features. Names are the dataset's column names in snake_case; train.py uses the same list."""
    model_config = ConfigDict(strict=True, extra='forbid')

    gender: Literal['Female', 'Male']
    customer_type: Literal['Loyal Customer', 'disloyal Customer']
    age: int = Field(ge=0, le=120)
    type_of_travel: Literal['Business travel', 'Personal Travel']
    class_: Literal['Business', 'Eco', 'Eco Plus'] = Field(alias='class')
    flight_distance: int = Field(ge=0, le=20_000)
    inflight_wifi_service: Rating
    departure_arrival_time_convenient: Rating
    ease_of_online_booking: Rating
    gate_location: Rating
    food_and_drink: Rating
    online_boarding: Rating
    seat_comfort: Rating
    inflight_entertainment: Rating
    on_board_service: Rating
    leg_room_service: Rating
    baggage_handling: int = Field(ge=1, le=5)  # never 0 in the dataset
    checkin_service: Rating
    inflight_service: Rating
    cleanliness: Rating
    departure_delay_in_minutes: Minutes
    arrival_delay_in_minutes: Minutes | None = None


FEATURES = [field.alias or name for name, field in Passenger.model_fields.items()]


class Prediction(BaseModel):
    id: int
    created_at: datetime
    passenger: Passenger
    satisfaction: Literal['satisfied', 'neutral or dissatisfied']
    probability: float = Field(ge=0, le=1, description='Probability of the predicted class')


class Reason(BaseModel):
    feature: str
    effect: Literal['raised', 'lowered'] = Field(description="Effect on the chance of 'satisfied'")


class ExplainedPrediction(Prediction):
    reasons: list[Reason] = Field(description='The three inputs that moved the model most, strongest first')
