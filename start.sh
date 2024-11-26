#!/bin/bash

if git pull; then
  ls | grep "job.o*"
  FNS=$?
  if [ -n ${FNS} ]; then
    mv job.o* logfiles/
    mv job.e* logfiles/
  else
    echo "Previous file does not exist"
  fi
  qsub job
fi