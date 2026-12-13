# Insurance Premium Category Prediction

![tests](https://github.com/kaseraaryan5-star/Insurance-premium-api/actions/workflows/tests.yml/badge.svg)

An end-to-end ML app: a trained model served through a FastAPI backend with validated inputs, plus a Streamlit frontend. It returns the predicted premium category along with the model's confidence and class probabilities.

![App screenshot](screenshot.png)

## 1. Problem Statement

Given a person's profile, predict their insurance premium category (**Low**, **Medium** or **High**).

**Inputs:** age, weight (kg), height (m), annual income (LPA), smoker (yes/no), city, occupation

**Derived features (computed automatically):**

- `bmi` from weight and height
- `age_group` (young, adult, middle_aged, senior)
- `lifestyle_risk` (low, medium, high) from smoking status and BMI
- `city_tier` (1, 2, 3) from the city (ignores capitals and extra spaces, accepts names like Bengaluru)

Inputs are validated with Pydantic (value ranges, allowed occupations), so bad requests are rejected before they reach the model.

## 2. Architecture Diagram

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI<br/>Frontend.py]
    S -->|POST /predict| A[FastAPI<br/>App.py]
    A --> V[Pydantic validation]
    V --> F[Feature engineering<br/>bmi, age_group, lifestyle_risk, city_tier]
    F --> M[Random Forest<br/>model.pkl]
    M --> A
    A -->|category, confidence, probabilities| S
```

## 3. Tech Stack

Python, FastAPI, Uvicorn, Pydantic, scikit-learn, pandas, Streamlit

### Project structure

| File | Purpose |
|------|---------|
| `App.py` | FastAPI app, input validation, feature engineering, `/predict` endpoint |
| `features.py` | Feature rules shared by the API and training |
| `Frontend.py` | Streamlit UI |
| `Fastapi_ml_models.py` | Feature engineering and model training (generates `model.pkl`) |
| `model.pkl` | Trained model |
| `insurance.csv` | Training data |

## 4. Installation & Setup

```bash
git clone https://github.com/kaseraaryan5-star/Insurance-premium-api.git
cd Insurance-premium-api
pip install -r requirements.txt

# Terminal 1: backend
uvicorn App:app --reload

# Terminal 2: frontend
streamlit run Frontend.py
```

The API docs are available at http://127.0.0.1:8000/docs. To point the frontend to a different backend, set the `API_URL` environment variable.

### Run with Docker

~~~bash
docker build -t insurance-api .
docker run -p 8000:8000 insurance-api
~~~

## 5. Working Demo

Live demo: https://aryan-insurance-premium.streamlit.app/

API docs: https://insurance-premium-api-8qfn.onrender.com/docs

The API runs on a free server, so the first request can take about a minute.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 30,
    "weight": 65,
    "height": 1.7,
    "income_lpa": 10,
    "smoker": false,
    "city": "Mumbai",
    "occupation": "private_job"
  }'
```

Response:

```json
{
  "response": {
    "predicted_category": "Low",
    "confidence": 0.78,
    "class_probabilities": { "High": 0, "Low": 0.78, "Medium": 0.22 }
  }
}
```

## 6. Testing Instructions

Run the automated tests:

~~~bash
pip install -r requirements-dev.txt
python3 -m pytest -q
~~~

The tests cover a valid prediction, invalid inputs (which must return 422) and the `/health` endpoint.

## 7. Evaluation Results

Random Forest classifier trained on a small dataset (100 rows).

| Method | Accuracy |
|--------|----------|
| 5-fold cross-validation | 0.72 (+/- 0.12) |
| Single train/test split (`random_state=42`, 20 test rows) | 0.55 |

With only 100 rows, scores vary a lot between splits, so treat these numbers as a rough indicator.

## 8. Limitations

- Very small training set (100 rows). Results are not reliable enough for real insurance decisions.
- Large gap between cross-validation (0.72) and the single split (0.55), which shows the high variance.
- The reported confidence is the model's class probability and has not been calibrated.
- Derived features (`age_group`, `lifestyle_risk`, `city_tier`) are rule-based, so the model depends on how those rules were defined.
- This is a learning project and not a real pricing tool.

## 9. Future Improvements

- [ ] Train on a larger dataset and report precision/recall per class
