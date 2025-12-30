# api/app.py
import logging
from fastapi import FastAPI

from .startup import startup_event, shutdown_event
from .routes import router

logger = logging.getLogger("api.app")
logging.basicConfig(level=logging.INFO)


def create_app() -> FastAPI:
    app = FastAPI(title="ModularAgent API")

    # include endpoints
    app.include_router(router)

    # lifecycle events
    app.add_event_handler("startup", lambda: startup_event(app))
    app.add_event_handler("shutdown", lambda: shutdown_event(app))

    logger.info("Created FastAPI application")
    return app
