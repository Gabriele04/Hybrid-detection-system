from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os

'''
web dashboard for the hybrid detection system.
'''

app = FastAPI(title="Hybrid Detection System Dashboard")

# Montiamo la cartella dei dati per servire video e JSON direttamente
app.mount("../resources", StaticFiles(directory="resources"), name="resources")

templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    # legge i file JSON disponibili nella cartella 'resources'
    videos = []
    if os.path.exists("../resources"):
        for file in os.listdir("../resources"):
            if file.endswith(".json"):
                video_name = file.replace(".json", ".mp4")
                videos.append({"json": file, "video": video_name})

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request, "videos": videos}
    )


if __name__ == "__main__":
    import uvicorn

    print("Avvio server su http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)