"""Delete old checkpoint versions on Hugging Face to free space. Run only when NO training is uploading.

    HF_TOKEN=... python tools/squash_hf.py USER/idd-checkpoints
"""
import os, sys
from huggingface_hub import HfApi

HfApi(token=os.environ["HF_TOKEN"]).super_squash_history(repo_id=sys.argv[1])
print("history squashed; current files are unchanged")
