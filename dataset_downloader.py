import tiktoken
import numpy as np
from datasets import load_dataset
import os
import requests

hf_token = "FILL ME IN"
fw = load_dataset("HuggingFaceFW/fineweb", name="sample-350BT", split="train", streaming=True, token=hf_token)
enc = tiktoken.get_encoding("gpt2")

NUM_TOKENS = 3*10**10
WRITE_BATCH_SIZE = 10**6
os.makedirs("Data", exist_ok=True)
tokenized_text = np.memmap(filename="Data/30BTokens.dat", dtype="uint16", mode="w+", shape=(30000100000,))
tokens_to_write = []
total_tokens = 0

print("Starting...")
counter = 0
for doc in fw:
    if (doc["language_score"] > 0.9 and doc["language"] == "en" and doc["token_count"] >= 300):
        tokens_to_write.extend(np.array(enc.encode(doc["text"], disallowed_special=())).astype("uint16"))
        tokens_to_write.append(50256)
        if(len(tokens_to_write) > WRITE_BATCH_SIZE or len(tokens_to_write) + total_tokens >= NUM_TOKENS):
            tokenized_text[total_tokens:total_tokens + len(tokens_to_write)] = tokens_to_write
            total_tokens += len(tokens_to_write)
            tokens_to_write = []
            if counter == 1000:
                counter = 0
                try:
                    requests.post("https://discord.com/api/webhooks/1582806332535209984/oZTUend5Bb3qyAtYna_yISYU0FitF7svGo-SUe-LxdBSxLRWNF2rtftG8aPEGC_xUa6_", json={"content": f"{total_tokens} / 30,000,000,000 : ({(total_tokens / 30000000000):.3f})"}, timeout=60)
                except:
                    pass
            counter += 1

        if(total_tokens >= NUM_TOKENS):
            break

tokenized_text.flush()
try:
    requests.post("https://discord.com/api/webhooks/1582806332535209984/oZTUend5Bb3qyAtYna_yISYU0FitF7svGo-SUe-LxdBSxLRWNF2rtftG8aPEGC_xUa6_", json={"content": "Download complete."}, timeout=60)
except:
    pass
os._exit(0)
