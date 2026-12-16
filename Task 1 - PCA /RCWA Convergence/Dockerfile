FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==2.4.6 \
    matplotlib==3.11.0 \
    boto3==1.43.40 \
    jax==0.10.2 \
    jaxlib==0.10.2 \
    fmmax==1.7.1

COPY Convergence_T_R.py .
COPY resource_monitor.py .
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
