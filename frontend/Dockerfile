FROM python:3.12-slim

WORKDIR /app

# Install dependencies
RUN pip install streamlit requests python-dotenv --no-cache-dir

# Copy frontend files
COPY app.py .
COPY api_client.py .

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Run Streamlit
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]

# Dockerfile by Basavraj Kotrashetti
