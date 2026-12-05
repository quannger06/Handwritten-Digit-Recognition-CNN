"""HTTP routes for the offline dashboard, inference and SQLite history."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src import config as c
from src.predict import feature_maps, predict_digit
from src.preprocessing import ImageInputError

from .database import History
from .schemas import Health, Prediction, Source
from .services import RecognitionService, configure_cpu, read_artifact

FRONT = c.ROOT / "frontend"
PAGES = {
    "recognition": "/",
    "architecture": "/architecture",
    "statistics": "/statistics",
    "history": "/history",
    "about": "/about",
}


def create_app(models=c.MODELS, metrics=c.METRICS, db_path=c.DB):
    @asynccontextmanager
    async def lifespan(app):
        configure_cpu()
        app.state.service = RecognitionService(models, metrics)
        app.state.history = History(db_path)
        yield

    app = FastAPI(title="DigitVision AI", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=FRONT / "static"), name="static")
    app.mount("/figures", StaticFiles(directory=c.FIGURES, check_dir=False), name="figures")
    templates = Jinja2Templates(directory=FRONT / "templates")

    @app.get("/docs", include_in_schema=False)
    def docs():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="DigitVision AI · API",
            swagger_js_url="/static/swagger/swagger-ui-bundle.js",
            swagger_css_url="/static/swagger/swagger-ui.css",
            swagger_favicon_url="/static/swagger/favicon-32x32.png",
            swagger_ui_parameters={"validatorUrl": None},
        )

    def view(page):
        def render(request: Request):
            name = "index" if page == "recognition" else page
            return templates.TemplateResponse(
                request=request,
                name=name + ".html",
                context={
                    "page": page,
                    "structure": app.state.service.structure,
                },
            )

        return render

    for name, path in PAGES.items():
        app.add_api_route(
            path, view(name), methods=["GET"], name=name, response_class=HTMLResponse, include_in_schema=False
        )

    @app.get("/api/health", response_model=Health)
    def health():
        ready = app.state.service.model is not None
        return {"model_ready": ready, "status": "Model Ready" if ready else "Model Not Available"}

    def inference_input(file):
        model = app.state.service.model
        if model is None:
            raise HTTPException(
                503, "Model Not Available. Train and select a checkpoint, then restart the server."
            )
        if file.size is not None and file.size > c.MAX_BYTES:
            raise HTTPException(413, "Image exceeds the 5 MiB limit.")
        return model, file.file.read(c.MAX_BYTES + 1)

    @app.post("/api/feature-maps")
    def activations(file: Annotated[UploadFile, File()]):
        model, data = inference_input(file)
        try:
            return feature_maps(model, data)
        except ImageInputError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    @app.post("/api/predict", response_model=Prediction)
    def predict(file: Annotated[UploadFile, File()], source: Annotated[Source, Form()] = "upload"):
        model, data = inference_input(file)
        try:
            result = predict_digit(model, data, previews=True)
        except ImageInputError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        result["id"] = app.state.history.add(result, source)
        return result

    @app.get("/api/model-info")
    def model_info():
        service = app.state.service
        return {**service.structure, **service.info, "model_ready": service.model is not None}

    @app.get("/api/metrics")
    def metrics_view():
        result = app.state.service.evaluation()
        return {
            "evaluated": bool(result),
            "status": "Evaluated" if result else "Not evaluated yet",
            "evaluation": result,
            "dataset": read_artifact(metrics / "dataset_statistics.json"),
        }

    @app.get("/api/training-history")
    def training_history():
        return {"epochs": app.state.service.history()}

    @app.get("/api/history")
    def history(
        digit: int | None = Query(None, ge=0, le=9),
        search: str = Query("", max_length=100),
        sort: Literal["newest", "oldest", "confidence", "digit", "fastest"] = "newest",
        page: int = Query(1, ge=1, le=1000000),
        size: int = Query(20, ge=1, le=100),
    ):
        return app.state.history.page(digit, search, sort, page, size)

    @app.delete("/api/history/{record_id}")
    def delete_one(record_id: int):
        if not app.state.history.delete(record_id):
            raise HTTPException(404, "Record not found.")
        return {"deleted": 1}

    @app.delete("/api/history")
    def delete_all(confirm: bool = False):
        if not confirm:
            raise HTTPException(400, "Confirm deletion with confirm=true.")
        return {"deleted": app.state.history.delete()}

    return app
