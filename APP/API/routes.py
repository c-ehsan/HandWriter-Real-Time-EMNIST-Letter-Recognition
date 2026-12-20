from fastapi import APIRouter , UploadFile , File,HTTPException,status,Request,Form
from .schemas import PredictionResponse,PredictionRequest
from .image_processor import ImageProcessor
from .validators import validate_upload_file
import numpy as np 
import cv2
router=APIRouter()

@router.get("/")
def home():
    return{
        "message":"Emnist API is running",
        "status":"success"
    }


@router.post("/predict",response_model=PredictionResponse)
async def predict(
    request:Request,
    file:UploadFile=File(...),
    confidence_threshold: float = Form(default=0.5)
):

    prediction_request=PredictionRequest(confidence_threshold=confidence_threshold)


    contents= await validate_upload_file(file)


    try:
        image_array=np.frombuffer(
            contents,
            dtype=np.uint8
        )

        image=cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Invalid image data")

        processed_image=ImageProcessor(image)
        processed_image=processed_image.process()

        service=request.app.state.prediction_service
        result=service.predict(processed_image)

        if result["confidence"]<prediction_request.confidence_threshold:
            result["predicted_character"]=None
            result["predicted_class"]=None
            result["accepted"]=False



        return result




    except ValueError as exc:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc)
        )


    except Exception as exc:

        print(f"Error type: {type(exc).__name__}")
        print(f"Error message: {exc}")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed"
        )

    finally:
        await file.close()


    






