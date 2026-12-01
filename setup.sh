#!/bin/bash
# One-time setup: folders, .env, the image, and the Airflow database.
# If port 8080 is taken on your machine, run it as: AIRFLOW_PORT=8081 ./setup.sh
set -e

# Stop anything left over from an earlier run of this lab and remove its database volume
docker compose down -v --remove-orphans

mkdir -p ./logs ./plugins ./config ./working_data ./results

# Containers write files as your user, so they stay editable on the host
echo "AIRFLOW_UID=$(id -u)" > .env
echo "AIRFLOW_PORT=${AIRFLOW_PORT:-8080}" >> .env

docker compose build
docker compose up --exit-code-from airflow-init airflow-init
