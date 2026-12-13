import logging
import pickle
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, computed_field

import features

# Import the ml model
with open(Path(__file__).parent / 'model.pkl', 'rb') as f:
    model = pickle.load(f)
app = FastAPI()


# Pydantic model to validate incoming data
class UserInput(BaseModel):

    age: Annotated[int, Field(..., gt=0,lt=120,description='Age of the user')]
    weight: Annotated[float, Field(..., gt=0,description='Weight of the user')]
    height: Annotated[float, Field(..., gt=0,lt=2.5,description='Height of the user')]
    income_lpa: Annotated[float, Field(..., gt=0,lt=120,description='Annual salary of the user in LPA')]
    smoker: Annotated[bool, Field(..., description='Is user a smoker')]
    city: Annotated[str, Field(..., description='The city that the user belongs to')]
    occupation: Annotated[Literal['retired', 'freelancer', 'student', 'government_job',
       'business_owner', 'unemployed', 'private_job'],Field(..., description='Occupation of the user')]

    @computed_field
    @property
    def bmi(self) -> float:
        return features.bmi(self.weight, self.height)

    @computed_field
    @property
    def lifestyle_risk(self) -> str:
        return features.lifestyle_risk(self.smoker, self.bmi)

    @computed_field
    @property
    def age_group(self) -> str:
        return features.age_group(self.age)

    @computed_field
    @property
    def city_tier(self) -> int:
        return features.city_tier(self.city)

@app.post('/predict')
def predict_premium(data: UserInput):

    input_df = pd.DataFrame([{
        'bmi': data.bmi,
        'age_group': data.age_group,
        'lifestyle_risk': data.lifestyle_risk,
        'city_tier': data.city_tier,
        'income_lpa': data.income_lpa,
        'occupation': data.occupation
    }])

    predicted_class = str(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    class_probs = {str(c): round(float(p), 4) for c, p in zip(model.classes_, probabilities)}

    return JSONResponse(status_code=200, content={
        'response': {
            'predicted_category': predicted_class,
            'confidence': round(float(max(probabilities)), 4),
            'class_probabilities': class_probs
        }
    })


@app.get("/health")
def health():
    return {"status": "ok"}


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("insurance_api")


@app.middleware("http")
async def log_requests(request, call_next):
    response = await call_next(request)
    logger.info("%s %s %s", request.method, request.url.path, response.status_code)
    return response
