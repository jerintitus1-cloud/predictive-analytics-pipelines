# 1. Use an official lightweight Python runtime as a parent image
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy the requirements file first to use Docker's build cache
COPY requirements.txt .

# 4. Install the data science and API libraries from requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy all project files into the container
COPY . .

# 6. Expose port 8000 for our upcoming API layer
EXPOSE 8000

# 7. Default command (this gets overridden by docker-compose for the API service)
CMD ["python3", "src/model_training.py"]