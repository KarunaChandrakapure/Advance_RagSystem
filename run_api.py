import uvicorn

from rag.config import API_HOST, API_PORT


if __name__ == "__main__":
    uvicorn.run(
        "rag.api:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )
