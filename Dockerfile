FROM tensorflow/tensorflow:2.20.0

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

RUN chmod +x /app/entrypoint.sh
EXPOSE 5000

ENTRYPOINT ["/app/entrypoint.sh"]
