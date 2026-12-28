"""Validate a single FD001 engine history and predict at its last cycle."""

from typing import Annotated, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cmapss.artifacts import predict_pair
from cmapss.data import COLUMNS

PositiveID = Annotated[int, Field(gt=0, le=2**53 - 1)]
Score = Annotated[float, Field(ge=0, le=1)]


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Observation(StrictRecord):
    cycle: PositiveID
    settings: list[float] = Field(min_length=3, max_length=3)
    sensors: list[float] = Field(min_length=21, max_length=21)


class EngineHistory(StrictRecord):
    engine_id: PositiveID
    history: list[Observation] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def check_cycles(self) -> Self:
        end = self.history[-1].cycle
        if [row.cycle for row in self.history] != list(range(max(1, end - 19), end + 1)):
            raise ValueError("Supply the last min(final cycle, 20) consecutive cycles in order")
        return self


class Prediction(StrictRecord):
    engine_id: PositiveID
    cycle: PositiveID
    rul_cycles: float = Field(ge=0)
    risk_score_30: Score = Field(description="Model score, not a calibrated probability")
    threshold: Score
    alert_30: bool
    model_version: str


def predict_engine(bundle, request: EngineHistory) -> Prediction:
    """Use the same fitted transformations as offline prediction, without drift alerts."""
    models, config = bundle
    history = pd.DataFrame(
        [[request.engine_id, row.cycle, *row.settings, *row.sensors] for row in request.history],
        columns=COLUMNS,
    )
    rul, score, alert = predict_pair(models, config, history)
    return Prediction(
        engine_id=request.engine_id,
        cycle=request.history[-1].cycle,
        rul_cycles=float(rul[-1]),
        risk_score_30=float(score[-1]),
        threshold=config["threshold"],
        alert_30=bool(alert[-1]),
        model_version=config["model_version"],
    )
