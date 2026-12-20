#Schemas
from pydantic import BaseModel , Field,ConfigDict
from typing import Optional
class PredictionRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    #Min of the confidence_threshold that you want to model have
    confidence_threshold:float=Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold"
    )

class PredictionResponse(BaseModel):
    predicted_class:int=Field(ge=0 , le=25)
    predicted_character:Optional[str]=Field(
        default=None,
        min_length=1,
        max_length=1
    )

    confidence:float=Field(
        ge=0.0,
        le=1.0
    )

    accepted:bool=Field(default=True)


