from fastapi import FastAPI

app = FastAPI(title="ALM Demo Backend")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
