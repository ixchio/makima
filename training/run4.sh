#!/bin/bash
# Same as run.sh, but jemalloc keeps freed memory (no page-fault churn) and the memory guard sits higher.
cd /home/user
while true; do
  TORCHINDUCTOR_COMPILE_THREADS=1 MALLOC_CONF=background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1,thp:always LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 python3 mk/train.py --data /home/user/data/train3.jsonl \
    --dev /home/user/data/dev.jsonl --out /home/user/run --lr 8e-5 --tokens_per_batch 4096 --epochs 1 \
    --wall 100 --save_every 5 --bf16 1 --threads 4 --compile 1 --log_every 10 --eval_every 150 --max_gb 12.5 >> /home/user/run/train.out 2>&1
  rc=$?; if [ $rc -eq 0 ]; then echo "FINISHED $(date -u)" >> /home/user/run/train.out; break; fi
  echo "restart rc=$rc $(date -u)" >> /home/user/run/train.out; sleep 5
done
