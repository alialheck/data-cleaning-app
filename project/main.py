"""The web app: middleware, static files and routes put together.

    app/routes/    HTTP endpoints            app/pipeline.py  one file, start to end
    app/auth.py    accounts and sessions     app/etl/         the cleaning engine
    app/limits.py  overload protection       app/tasks.py     background jobs (Celery)
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import auth, limits, logs, storage
from app.config import ROOT
from app.routes import accounts, batch, files, rules

logs.setup()


@asynccontextmanager
async def lifespan(_app):
    await asyncio.to_thread(auth.sync_admin)
    await asyncio.to_thread(storage.sweep_leftovers)
    await asyncio.to_thread(limits.processes.warm_up)
    yield
    limits.processes.close()


# no interactive API docs: they load scripts from another server
app = FastAPI(title="Data Cleaning App", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(limits.BodyLimit)
app.add_middleware(auth.AuthGuard)         # sign-in before any body is read
app.add_middleware(logs.RequestLog)        # outermost

# stylesheet, scripts and fonts - bundled, so pages never call another server
for folder in ("static", "logo"):
    app.mount(f"/{folder}", StaticFiles(directory=str(ROOT / "templates" / folder)), name=folder)

for module in (accounts, files, batch, rules):
    app.include_router(module.router)
