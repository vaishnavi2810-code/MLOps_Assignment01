from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel, Field
from predict import predict_data, load_model


app = FastAPI()

class WineData(BaseModel):
    """
    Pydantic BaseModel representing the chemical analysis of a wine sample.

    Every measurement in the Wine dataset is positive, so each field is
    validated with gt=0: a zero or negative value is rejected with a 422 error.
    """
    alcohol: float = Field(gt=0, description="Alcohol content (%)")
    malic_acid: float = Field(gt=0, description="Malic acid (g/L)")
    ash: float = Field(gt=0, description="Ash (g/L)")
    alcalinity_of_ash: float = Field(gt=0, description="Alcalinity of ash")
    magnesium: float = Field(gt=0, description="Magnesium (mg/L)")
    total_phenols: float = Field(gt=0, description="Total phenols")
    flavanoids: float = Field(gt=0, description="Flavanoids")
    nonflavanoid_phenols: float = Field(gt=0, description="Nonflavanoid phenols")
    proanthocyanins: float = Field(gt=0, description="Proanthocyanins")
    color_intensity: float = Field(gt=0, description="Color intensity")
    hue: float = Field(gt=0, description="Hue")
    od280_od315_of_diluted_wines: float = Field(gt=0, description="OD280/OD315 of diluted wines")
    proline: float = Field(gt=0, description="Proline (mg/L)")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
                "magnesium": 127.0, "total_phenols": 2.8, "flavanoids": 3.06,
                "nonflavanoid_phenols": 0.28, "proanthocyanins": 2.29, "color_intensity": 5.64,
                "hue": 1.04, "od280_od315_of_diluted_wines": 3.92, "proline": 1065.0,
            }]
        }
    }

class WineResponse(BaseModel):
    response: int
    class_name: str

class ModelInfoResponse(BaseModel):
    model_type: str
    n_features: int
    feature_names: list[str]
    classes: list[str]
    test_accuracy: float



"""Modern web apps use a technique named routing. This helps the user remember the URLs.
For instance, instead of having /booking.php they see /booking/. Instead of /account.asp?id=1234/
they’d see /account/1234/."""

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    """Concurrent (multiple tasks can run simultaneously)"""
    return {"status": "healthy"}

@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    """
    Describe the model currently being served.
    Returns:
        ModelInfoResponse: The model's type, its input features, the classes it
        predicts, and its accuracy on the held-out test set.
    Raises:
        HTTPException: Returns a 500 status code if the model file cannot be loaded.
    """
    try:
        bundle = load_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ModelInfoResponse(
        model_type=type(bundle["model"]).__name__,
        n_features=len(bundle["feature_names"]),
        feature_names=bundle["feature_names"],
        classes=bundle["target_names"],
        test_accuracy=round(bundle["test_accuracy"], 4),
    )

@app.post("/predict", response_model=WineResponse)
async def predict_wine(wine_features: WineData):
    """
    Predict the wine cultivar based on its chemical analysis.
    Args:
        wine_features (WineData): The 13 chemical measurements of the sample.
    Returns:
        WineResponse: A response object containing:
            - response (int): The predicted class (0, 1, or 2)
            - class_name (str): The name of the predicted class
    Raises:
        HTTPException: Returns a 500 status code with error details if prediction fails.
    """
    try:
        # Field order must match the column order the model was trained on
        features = [[
            wine_features.alcohol, wine_features.malic_acid, wine_features.ash,
            wine_features.alcalinity_of_ash, wine_features.magnesium,
            wine_features.total_phenols, wine_features.flavanoids,
            wine_features.nonflavanoid_phenols, wine_features.proanthocyanins,
            wine_features.color_intensity, wine_features.hue,
            wine_features.od280_od315_of_diluted_wines, wine_features.proline,
        ]]

        prediction = int(predict_data(features)[0])
        class_name = load_model()["target_names"][prediction]
        return WineResponse(response=prediction, class_name=class_name)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
