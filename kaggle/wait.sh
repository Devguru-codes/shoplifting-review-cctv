#!/bin/sh
# wait.sh <owner/kernel>: block until the job ends, then print the end of its log
until s=$(python -m kaggle kernels status "$1" 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL"; do sleep 20; done
echo "$s"; python -m kaggle kernels logs "$1" 2>&1 | grep -v "^$" | tail -${2:-25}
