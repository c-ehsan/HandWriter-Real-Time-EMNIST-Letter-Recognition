#import libraries and create global variable
from fastapi import FastAPI,status,HTTPException
from fastapi.responses import JSONResponse
from typing import Optional
import uvicorn

class FastapiProvider:
    def __init__(self):
        self.app=FastAPI()



    def register_routes(self):
        pass



    def run(self):
        uvicorn.run(app=self.app,host="127.0.0.1",port=8000)



    





