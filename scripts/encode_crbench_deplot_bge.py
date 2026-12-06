from __future__ import annotations



import glob

import json

from pathlib import Path



import numpy as np

import torch

import torch.nn.functional as F

from tqdm import tqdm

from transformers import AutoModel, AutoTokenizer





MODEL_NAME = "BAAI/bge-base-en-v1.5"

CACHE_DIR = Path("cache/crbench/emb")

BATCH_SIZE = 64





def load_deplot_tables():

    tables = {}



    for path in sorted(glob.glob("cache/crbench/deplot.shard*.jsonl")):

        with open(path) as f:

            for line in f:

                if not line.strip():

                    continue



                row = json.loads(line)

                cid = row["chart_id"]

                table = row.get("table", "").strip()



                if table:

                    tables[cid] = table



    return tables





def mean_pool(last_hidden_state, attention_mask):

    mask = attention_mask.unsqueeze(-1).float()



    summed = (last_hidden_state * mask).sum(dim=1)

    counts = mask.sum(dim=1).clamp(min=1e-9)



    return summed / counts





def main():

    tables = load_deplot_tables()



    print("DePlot tables:", len(tables))



    if len(tables) != 688:

        print(

            "WARNING: expected 688 controlled-group tables, "

            f"found {len(tables)}"

        )



    ids = sorted(tables)

    texts = [tables[cid] for cid in ids]



    device = "cuda" if torch.cuda.is_available() else "cpu"



    print("Device:", device)

    print("Model:", MODEL_NAME)



    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()



    all_embeddings = []



    for start in tqdm(

        range(0, len(texts), BATCH_SIZE),

        desc="BGE DePlot",

    ):

        batch = texts[start:start + BATCH_SIZE]



        encoded = tokenizer(

            batch,

            padding=True,

            truncation=True,

            max_length=512,

            return_tensors="pt",

        )



        encoded = {

            k: v.to(device)

            for k, v in encoded.items()

        }



        with torch.inference_mode():

            output = model(**encoded)



            emb = mean_pool(

                output.last_hidden_state,

                encoded["attention_mask"],

            )



            emb = F.normalize(emb, p=2, dim=1)



        all_embeddings.append(

            emb.cpu().numpy().astype(np.float16)

        )



    embeddings = np.concatenate(all_embeddings, axis=0)



    CACHE_DIR.mkdir(parents=True, exist_ok=True)



    np.save(

        CACHE_DIR / "deplot_table.npy",

        embeddings,

    )



    with open(

        CACHE_DIR / "deplot_table.ids.json",

        "w",

    ) as f:

        json.dump(ids, f)



    print("")

    print("Saved:")

    print(CACHE_DIR / "deplot_table.npy")

    print(CACHE_DIR / "deplot_table.ids.json")

    print("")

    print("Embeddings:", embeddings.shape)

    print("IDs:", len(ids))





if __name__ == "__main__":

    main()
