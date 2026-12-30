import os

# Test files run in parallel. Idle OpenMP threads must sleep, not spin, or tree fits crawl.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
