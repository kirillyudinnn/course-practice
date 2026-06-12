FROM python3.12

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    REPO_ROOT=/app

COPY ./requirements-base.txt .
COPY docker/pipelines/beeformer/requirements_pipeline.txt .

RUN pip install -U pip & pip install --no-cache-dir -r requirements_pipeline.txt 

COPY ./src/ ./src
COPY ./conf ./conf
COPY ./pipelines ./pipelines

COPY ./conf/datasource/clearml/clearml.conf /root/clearml.conf

RUN chmod +x src/pipeline_runner.py

ENTRYPOINT ["python", "src/pipeline_runner.py"]
CMD ["beeformer"]
