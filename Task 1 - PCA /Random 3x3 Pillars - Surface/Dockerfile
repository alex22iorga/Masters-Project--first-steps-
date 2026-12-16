FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==2.4.6 \
    matplotlib==3.11.0 \
    pandas==3.0.3 \
    boto3==1.43.40 \
    jax==0.10.2 \
    jaxlib==0.10.2 \
    fmmax==1.7.1

COPY LPA.py .
COPY diameters_only.zip ./batch_sweep_3x3matrix.zip
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
