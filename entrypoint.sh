#!/bin/bash
set -e

echo "Starting Flask Gunicorn server..."
exec gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 4 --timeout 300 app:app
