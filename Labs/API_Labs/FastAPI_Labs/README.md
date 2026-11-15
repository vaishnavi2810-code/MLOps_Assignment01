
---
- Video Explanation: [FastAPI lab](https://www.youtube.com/watch?v=KReburHqRIQ&list=PLcS4TrUUc53LeKBIyXAaERFKBJ3dvc9GZ&index=4)
- Blog: [FastAPI Lab-1](https://www.mlwithramin.com/blog/fastapi-lab1)

---

## Overview

In this Lab, we will learn how to expose ML models as APIs using [FastAPI](https://fastapi.tiangolo.com/) and [uvicorn](https://www.uvicorn.org/).
1. **FastAPI**: FastAPI is a modern, fast (high-performance), web framework for building APIs with Python based on standard Python type hints.
2. **uvicorn**: Uvicorn is an [Asynchronous Server Gateway Interface - ASGI](https://youtu.be/vKjCkeJGbNk) web server implementation for Python. It is often used to serve FastAPI aplications.

The workflow involves the following steps:
1. Training a Random Forest Classifier on the Wine dataset.
2. Serving the trained model as an API using FastAPI and uvicorn.

## Changes from the original lab

The original lab trained a Decision Tree on the Iris dataset. This version makes the following changes:

| Change | What was done | Where |
| --- | --- | --- |
| **Dataset** | Replaced Iris (4 features) with scikit-learn's [Wine dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset): 178 samples, 13 chemical measurements, 3 cultivars (`class_0`, `class_1`, `class_2`). The split is now stratified so each class is represented in the test set. | `src/data.py` |
| **Model** | Replaced the Decision Tree with a `RandomForestClassifier` (100 trees, `max_depth=5`). The model is saved together with its feature names, class names and test accuracy in `model/wine_model.pkl`. | `src/train.py` |
| **New endpoint** | Added `GET /model-info`, which reports the model type, its input features, the classes it predicts and its test accuracy. | `src/main.py` |
| **Input validation** | Every field of the `WineData` request body uses `Field(gt=0)`. All Wine measurements are positive, so a zero or negative value is rejected with a `422 Unprocessable Entity` error before it reaches the model. | `src/main.py` |
| **Richer response** | `/predict` now returns the class name as well as the class number. | `src/main.py` |
| **Model loading** | The model is loaded from disk once and cached (`functools.lru_cache`), instead of on every request. | `src/predict.py` |

## Setting up the lab

1. Create a virtual environment (e.g. **fastapi_lab1_env**):
    ```bash
    python3 -m venv fastapi_lab1_env
    ```
2. Activate the environment and install the required packages:
    ```bash
    source fastapi_lab1_env/bin/activate      # macOS / Linux
    pip install -r requirements.txt
    ```
    If `uvicorn` later gives **command not found**, the environment isn't activated in your current terminal. Run the `source` command again (it must be run in every new terminal).

### Project structure

```
FastAPI_Labs
├── assets/
├── fastapi_lab1_env/
├── model/
│   └── wine_model.pkl      # created by train.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── main.py
│   ├── predict.py
│   └── train.py
├── README.md
└── requirements.txt
```

Note:
- **fastapi[all]** in **requirements.txt** will install optional additional dependencies for fastapi which contains **uvicorn** too.

## Running the Lab

All commands are run from inside **src/**, because the scripts import each other directly and use the relative path `../model/wine_model.pkl`.

1. Move into the **src/** folder:
    ```bash
    cd src
    ```
2. Train the Random Forest Classifier. This prints the test accuracy and saves `model/wine_model.pkl`:
    ```bash
    python train.py
    ```
3. Serve the trained model as an API:
    ```bash
    uvicorn main:app --reload
    ```
4. Testing endpoints - to view the documentation of your API you can use [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) (or) [http://localhost:8000/docs](http://localhost:8000/docs) after you run your FastAPI app.
    
![API page](assets/docs.png)
   
You can also test out the results of your endpoints by interacting with them. Click on the dropdown button of your endpoint -> Try it out -> Fill the Request body (the `/predict` body is pre-filled with a sample wine) -> Click on Execute button.

![API response](assets/api_response.png)

- You can also use other tools like [Postman](https://www.postman.com/) for API testing.

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Health check. Returns `{"status": "healthy"}`. |
| `GET` | `/model-info` | Describes the model being served. |
| `POST` | `/predict` | Predicts the cultivar of a wine sample from its 13 measurements. |

**`GET /model-info`**

```bash
curl http://127.0.0.1:8000/model-info
```
```json
{
  "model_type": "RandomForestClassifier",
  "n_features": 13,
  "feature_names": ["alcohol", "malic_acid", "ash", "...", "proline"],
  "classes": ["class_0", "class_1", "class_2"],
  "test_accuracy": 1.0
}
```

**`POST /predict`**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
       "magnesium": 127, "total_phenols": 2.8, "flavanoids": 3.06,
       "nonflavanoid_phenols": 0.28, "proanthocyanins": 2.29, "color_intensity": 5.64,
       "hue": 1.04, "od280_od315_of_diluted_wines": 3.92, "proline": 1065}'
```
```json
{"response": 0, "class_name": "class_0"}
```

**Validation example:** sending `"alcohol": -1` in the same request returns `422 Unprocessable Entity`:

```json
{
  "detail": [{
    "type": "greater_than",
    "loc": ["body", "alcohol"],
    "msg": "Input should be greater than 0",
    "input": -1,
    "ctx": {"gt": 0.0}
  }]
}
```


### FastAPI Syntax

- The instance of FASTAPI class can be defined as:
    ```bash
    app = FastAPI()
     ```
- When you run a FastAPI application, you often pass this app instance to an ASGI server uvicorn. The server then uses the app instance to handle incoming web requests and send responses based on the routes and logic you’ve defined in your FastAPI application.
- To run a FastAPI application, run:
    ```
    uvicorn main:app --reload
    ```
- In this command, **main** is the name of the Python file containing your app instance (without the .py extension), and **app** is the name of the instance itself. The **--reload** flag tells uvicorn to restart the server whenever code changes are detected, which is useful during development and should not be used in production.
- All the functions which should be used as API should be prefixed by **@app.get("/followed_by_endpoint_name")** or **@app.post("/followed_by_endpoint_name")**. This particular syntax is used to define route handlers (which function should handle an incoming request based on the URL and HTTP method), which are the functions responsible for responding to client requests to a given endpoint.
    1. **Decorator (@)**: This symbol is used to define a decorator, which is a way to dynamically add functionality to functions or methods. In FastAPI, decorators are used to associate a function with a particular HTTP method and path.
    2. **App Instance (app)**: This represents an instance of the FastAPI class. It is the core of your application and maintains the list of defined routes, request handlers, and other configurations.
    3. **HTTP Method (get, post, etc.)**: The HTTP method specifies the type of HTTP request the route will respond to. For example, get is used for retrieving data, and post is used for sending data to the server. FastAPI provides a decorator for each standard HTTP method, such as @app.put, @app.delete, @app.patch, and @app.options, allowing you to define handlers for different types of client requests. For detailed info refer to this webiste by [Mdn](https://developer.mozilla.org/en-US/docs/Web/HTTP/Methods).
    4. **Path/Endpoint ("/endpoint_name")**: This is the URL path where the API will be accessible. When a client makes a request to this path using the specified HTTP method, FastAPI will execute the associated function and return the response.
- Using **async** in FastAPI allows for non-blocking operations, enabling the server to handle other requests while waiting for I/O tasks, like database queries or model loading, to complete. This leads to improved concurrency and resource utilization, enhancing the application's ability to manage multiple simultaneous requests efficiently.

### Data Models in FastAPI

##### 1. WineData class

```python
class WineData(BaseModel):
    alcohol: float = Field(gt=0, description="Alcohol content (%)")
    malic_acid: float = Field(gt=0, description="Malic acid (g/L)")
    ...
    proline: float = Field(gt=0, description="Proline (mg/L)")
```

The **WineData** class is a [Pydantic model](https://docs.pydantic.dev/latest/concepts/models/) which defines the expected structure of the data for a request body. When you use it as a type annotation for a route operation parameter, FastAPI will perform the following actions:
- **Request Body Reading:** FastAPI will read the request body as JSON.
- **Data Conversion:** It will convert the corresponding types, if necessary.
- **Data Validation:** It will validate the data. If the data is invalid, it will return a 422 Unprocessable Entity error response with details about what was incorrect.

[`Field`](https://docs.pydantic.dev/latest/concepts/fields/) adds constraints on top of the type. `gt=0` means "greater than 0"; Pydantic also supports `ge` (≥), `lt` (<), `le` (≤) and more. The `description` appears in the `/docs` page, and `json_schema_extra` provides the example body that pre-fills "Try it out".

#### 2. WineResponse class

```python
class WineResponse(BaseModel):
    response: int
    class_name: str
```

The **WineResponse** class is another Pydantic model that defines the structure of the response data for an endpoint. When you specify **response_model=WineResponse** in a route operation, it tells FastAPI to:
- **Serialize the Output**: Convert the output data to JSON format according to the WineResponse model.
- **Document the API**: Include the WineResponse model in the generated API documentation, so API consumers know what to expect in the response.

The `/model-info` endpoint uses a third model, **ModelInfoResponse**, in the same way.


---

### FastAPI features

1. **Request Body Reading**: When a client sends a request to a FastAPI endpoint, the request can include a body with data. For routes that expect data (commonly POST, PUT, or PATCH requests), this data is often in JSON format. FastAPI automatically reads the request body by checking the Content-Type header, which should be set to application/json for JSON payloads.
2. **Data Conversion**: Once the request body is read, FastAPI utilizes Pydantic models to parse the JSON data. Pydantic attempts to construct an instance of the specified model using the data from the request body. During this instantiation, Pydantic converts the JSON data into the proper Python data types as declared in the model.
    - For instance, if the JSON object has a field like petal_length with a value of "5.1" (a string), and the model expects a float, Pydantic will transform the string into a float. If conversion isn't possible (say, the value was "five point one"), Pydantic will raise a validation error.
3. **Data Validation**: Pydantic checks that all required fields are present and that the values are of the correct type, adhering to any constraints defined in the model (such as string length or number range). If the validation passes, the endpoint has a verified Python object to work with. If validation fails (due to missing fields, incorrect types, or constraint violations), FastAPI responds with a 422 Unprocessable Entity status. This response includes a JSON body detailing the validation errors, aiding clients in correcting their request data.
4. **Error Handling**: Error handling in FastAPI can be effectively managed using the HTTPException class. HTTPException is used to explicitly signal an HTTP error status code and return additional details about the error. When an HTTPException is raised within a route, FastAPI will catch the exception and use its content to form the HTTP response.
- **Instantiation**: The HTTPException class is instantiated with at least two arguments: status_code and detail. The status_code argument is an integer that represents the HTTP status code (e.g., 404 for Not Found, 400 for Bad Request). The detail argument is a string or any JSON-encodable object that describes the error.
- **Response**: When an HTTPException is raised, FastAPI sends an HTTP response with the status code specified. The detail provided in the HTTPException is sent as the body of the response in JSON format.

```python
from fastapi import FastAPI, HTTPException

app = FastAPI()

@app.get("/items/{item_id}")
async def read_item(item_id: int):
    item = get_item_by_id(item_id)  # Hypothetical function to fetch an item
    if item is None:
        raise HTTPException(status_code=404, detail=f"Item with ID {item_id} not found")
    return item
```

In this example, **get_item_by_id** is a function that retrieves an item based on its ID. If no item with the given ID is found, an HTTPException with a 404 Not Found status code is raised, and the detail message is customized to include the ID of the item that was not found.

FastAPI will catch this exception and return a response with a 404 status code and a JSON body like this:

```json
{
    "detail": "Item with ID 1 not found"
}
```
- For more information on how to handle errors in FASTAPI refer to this [documentation](https://fastapi.tiangolo.com/tutorial/handling-errors/).
