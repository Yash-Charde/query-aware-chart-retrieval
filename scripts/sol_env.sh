# Sourced by every Sol job: loads the Python environment and keeps big files in /scratch.
# (/home is capped at 100 GiB; /scratch has 100 TB per user but deletes files unused for 90 days.)
module load mamba/latest
source activate "${QACR_ENV:-qacr}"
export HF_HOME="/scratch/${USER:-$(whoami)}/hf_cache"        # model downloads (Qwen-7B alone is ~16 GB)
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1                        # live progress in the log files
