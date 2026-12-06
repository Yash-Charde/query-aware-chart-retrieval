from __future__ import annotations



import json

from pathlib import Path



import numpy as np

import torch

import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer





MODEL_NAME = "BAAI/bge-base-en-v1.5"

QUERIES = Path("data/processed/crbench/queries.jsonl")

OUT_DIR = Path("cache/crbench/emb")

BATCH_SIZE = 32





def load_queries():

    rows = []



    with open(QUERIES) as f:

        for line in f:

            if line.strip():

                rows.append(json.loads(line))



    return rows





def mean_pool(last_hidden_state, attention_mask):

    mask = attention_mask.unsqueeze(-1).float()

    summed = (last_hidden_state * mask).sum(dim=1)

    counts = mask.sum(dim=1).clamp(min=1e-9)

    return summed / counts





def main():

    queries = load_queries()



    ids = [q["query_id"] for q in queries]

    texts = [q["text"] for q in queries]



    device = "cuda" if torch.cuda.is_available() else "cpu"



    print("Queries:", len(queries))

    print("Device:", device)

    print("Model:", MODEL_NAME)



    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()



    embeddings = []



    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]



        encoded = tokenizer(

            batch,

            padding=True,

            truncation=True,

            max_length=512,

            return_tensors="pt",

        )



        encoded = {k: v.to(device) for k, v in encoded.items()}



        with torch.inference_mode():

            output = model(**encoded)



            emb = mean_pool(

                output.last_hidden_state,

                encoded["attention_mask"],

            )



            emb = F.normalize(emb, p=2, dim=1)



        embeddings.append(

            emb.cpu().numpy().astype(np.float16)

        )



    embeddings = np.concatenate(embeddings)



    OUT_DIR.mkdir(parents=True, exist_ok=True)



    np.save(

        OUT_DIR / "bge_query.npy",

        embeddings,

    )



    with open(

        OUT_DIR / "bge_query.ids.json",

        "w",

    ) as f:

        json.dump(ids, f)



    print("Embeddings:", embeddings.shape)

    print("IDs:", len(ids))





if __name__ == "__main__":

    main()
