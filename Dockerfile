FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY App.py features.py model.pkl ./
EXPOSE 8000
CMD ["uvicorn", "App:app", "--host", "0.0.0.0", "--port", "8000"]
