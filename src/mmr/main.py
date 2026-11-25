"""FastAPI application entrypoint for the Multilingual Helpdesk Model Router."""

from fastapi import FastAPI

app = FastAPI(title="Multilingual Helpdesk Model Router")


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}
