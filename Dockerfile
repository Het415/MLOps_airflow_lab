# The official image plus the libraries the DAG needs, installed once at build time
# instead of on every container start with _PIP_ADDITIONAL_REQUIREMENTS.
FROM apache/airflow:3.4.0

COPY requirements-airflow.txt /requirements-airflow.txt
RUN pip install --no-cache-dir "apache-airflow==3.4.0" -r /requirements-airflow.txt
