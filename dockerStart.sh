#!/bin/bash
cd "$(dirname "$0")"
docker compose --profile app up -d --build 2>&1 | tee docker.log
echo "Waiting for the site..." | tee -a docker.log
for i in $(seq 1 180); do
    curl -s -o /dev/null http://127.0.0.1:5001 && break
    sleep 5
done
docker compose --profile app logs app --tail 60 2>&1 | tee -a docker.log
