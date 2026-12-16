#!/bin/sh
set -eu

python Convergence_T_R.py

job_id="${AWS_BATCH_JOB_ID:-local}"
run_name="${1:-$job_id}"

for f in *.npz *.png *.csv; do
  [ -e "$f" ] || continue
  echo "Uploading $f to s3://${SCRATCH_BUCKET}/rcwa-convergence/${run_name}/$f ..."
  python -c "
import boto3, sys
boto3.client('s3').upload_file('$f', '${SCRATCH_BUCKET}', 'rcwa-convergence/${run_name}/$f')
"
done

echo "Done."
