#!/bin/sh
set -eu

python LPA.py

job_id="${AWS_BATCH_JOB_ID:-local}"
run_name="${1:-$job_id}"

for f in *.npz; do
  [ -e "$f" ] || continue
  echo "Uploading $f to s3://${SCRATCH_BUCKET}/random-3x3-lpa/${run_name}/$f ..."
  python -c "
import boto3, sys
boto3.client('s3').upload_file('$f', '${SCRATCH_BUCKET}', 'random-3x3-lpa/${run_name}/$f')
"
done

echo "Done."
