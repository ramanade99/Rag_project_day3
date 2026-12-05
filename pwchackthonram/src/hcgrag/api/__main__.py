import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("hcgrag.api.main:app_factory", factory=True, host=os.getenv("HOST", "0.0.0.0"),
                port=int(os.getenv("PORT", "8000")), workers=int(os.getenv("WEB_CONCURRENCY", "1")))
