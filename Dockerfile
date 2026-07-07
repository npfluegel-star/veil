# Veil private-inference server. Serves a packaged model bundle (client.zip / server.zip) mounted
# at /deploy. The container holds NO secret key — it only ever processes ciphertext.
#
#   veil package logistic_regression breast_cancer ./deploy     # on your machine
#   docker build -t veil .
#   docker run -p 8000:8000 -v $(pwd)/deploy:/deploy veil
#
# then from anywhere:  VeilClient("http://host:8000").predict(x)
FROM python:3.11-slim

WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir .

EXPOSE 8000
CMD ["veil", "serve", "/deploy", "--host", "0.0.0.0", "--port", "8000"]
