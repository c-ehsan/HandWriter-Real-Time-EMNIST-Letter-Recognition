#import libraries and create global variable
from contextlib import asynccontextmanager
from fastapi import FastAPI
from .routes import router
from .services import PredictionService
from pathlib import Path
import uvicorn


BASE_DIR=Path(__file__).resolve().parent.parent.parent
MODEL_PATH=BASE_DIR/"models"/"best_model.pkl"


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.prediction_service = PredictionService(
        model_path=str(MODEL_PATH)
    )

    yield

    app.state.prediction_service = None

class FastapiProvider:
    def __init__(self):
        self.app = FastAPI(
            title="EMNIST Recognition API",
            description="Handwritten Character Recognition",
            version="1.0.0",
            lifespan=lifespan
        )


        self.register_routes()




    def register_routes(self):
        self.app.include_router(router)

        



    def run(self):
        uvicorn.run(app=self.app,host="127.0.0.1",port=8000)


if __name__=="__main__":
    app=FastapiProvider()
    app.run()


    





