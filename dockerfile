# Use a lightweight Python image
FROM python:slim

# Set environment variables to prevent Python from writing .pyc files & Ensure Python output is not buffered
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory
WORKDIR /app

# Install system dependencies required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy the application code
COPY . .

# Install the package in editable mode
RUN pip install --no-cache-dir -e .

# Train the model before running the application.
# The GCP key is mounted as a build secret only for this step, so it is never stored in the image.
RUN --mount=type=secret,id=gcp_key,target=/tmp/gcp_key.json \
    GOOGLE_APPLICATION_CREDENTIALS=/tmp/gcp_key.json python pipeline/training_pipeline.py

# Expose the port that Flask runs on (application.py uses 8080)
EXPOSE 8080

# Command to run the app
CMD ["python", "application.py"]