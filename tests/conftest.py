import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the suite is cpu-only and must not touch a busy gpu
