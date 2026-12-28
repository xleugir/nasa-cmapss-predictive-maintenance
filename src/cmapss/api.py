"""Local inference service. Load a trusted bundle once per application lifespan."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from cmapss.artifacts import MODEL_VERSION, VIEWS, load_bundle
from cmapss.features import WINDOWS, predictor_sets
from cmapss.inference import EngineHistory, Prediction, predict_engine

DEFAULT_PATH = Path("artifacts") / MODEL_VERSION


def create_app(model_dir: Path = DEFAULT_PATH, *, loader=load_bundle) -> FastAPI:
    """Inject a loader for tests or use the local read-only model directory."""

    @asynccontextmanager
    async def lifespan(app):
        try:
            bundle = loader(model_dir)
            config = bundle[1]
            if not 0 <= config["threshold"] <= 1 or not config["model_version"]:
                raise ValueError("Invalid model configuration")
            spec = config["transform"]
            views = predictor_sets(spec["sensors"])
            if spec["windows"] != list(WINDOWS) or any(
                config["columns"][task] != views[view] for task, view in VIEWS.items()
            ):
                raise ValueError("Incompatible feature configuration")
            app.state.bundle = bundle
        except Exception:
            logging.getLogger(__name__).exception("Could not load inference bundle")
            app.state.bundle = None
        yield
        app.state.bundle = None

    api = FastAPI(title="FD001 predictive maintenance", version="1.0", lifespan=lifespan)

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        # Do not echo raw NaN or Infinity values into a JSON error response.
        errors = [{k: error[k] for k in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def ready():
        if api.state.bundle is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        return api.state.bundle

    @api.get("/health", responses={503: {"description": "Model unavailable"}})
    def health():
        """Check model readiness."""
        return {"status": "ok", "model_version": ready()[1]["model_version"]}

    @api.post("/predict", responses={503: {"description": "Model unavailable"}})
    def predict(payload: EngineHistory) -> Prediction:
        """Submit one engine in NASA column order, ending at the prediction cycle."""
        return predict_engine(ready(), payload)

    return api


app = create_app()
