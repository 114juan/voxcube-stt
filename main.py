"""Uvicorn entrypoint for running VoxCube STT directly."""

import uvicorn

from voxcube_stt.api.app import app
from voxcube_stt.config import settings

if __name__ == "__main__":
    uvicorn.run(app, host=settings.BIND_HOST, port=settings.PORT)
