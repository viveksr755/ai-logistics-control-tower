# 1. Use an official, lightweight Python runtime
FROM python:3.11-slim

# 2. Set the working directory in the container
WORKDIR /app

# 3. Install uv to handle dependencies quickly inside the container
RUN pip install uv

# 4. Install ONLY the dependencies required for the ML Microservice
RUN uv pip install --system fastapi uvicorn pydantic pandas scikit-learn xgboost joblib

# 5. Copy only the files needed for the API to run
COPY api.py .
COPY eta_model.pkl .

# 6. Expose the port the app runs on
EXPOSE 8000

# 7. Command to run the FastAPI server using Uvicorn
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]