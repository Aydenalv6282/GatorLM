from torch.optim import AdamW
from model import SLM
import tomllib
import numpy as np
import torch
from torch import nn
from pathlib import Path as pt
import math
from torch import optim
import requests
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# --- Config Imports ---
with open("config.toml", "rb") as f:
    config = tomllib.load(f)

# --- Model Configs ---
model_config = config["model"]
EMBEDDING_DIM = model_config["EMBEDDING_DIM"] # Size of the meaning vector
HIDDEN_DIM = model_config["HIDDEN_DIM"]
NUM_HEADS = model_config["NUM_HEADS"]
NUM_LAYERS = model_config["NUM_LAYERS"]
SEQ_LEN = model_config["SEQ_LEN"]
VOCAB_SIZE = model_config["VOCAB_SIZE"]

# --- Training Configs ---
training_config = config["training"]
NUM_TOKENS = training_config["NUM_TOKENS"]
BATCH_SIZE = training_config["BATCH_SIZE"] # Number of sequences in a batch
MICRO_BATCH_SIZE = training_config["MICRO_BATCH_SIZE"] # Number of sequences in a micro batch
MAX_LR = training_config["MAX_LR"]
MIN_LR = training_config["MIN_LR"]
GRAD_CLIP = training_config["GRAD_CLIP"]
WARMUP_FRAC = training_config["WARMUP_FRAC"]
COMPILE = training_config["COMPILE"]

NUM_ITERS = (NUM_TOKENS // SEQ_LEN) // MICRO_BATCH_SIZE
NUM_SCH_ITERS = (NUM_TOKENS // SEQ_LEN) // BATCH_SIZE

# --- Logging Configs ---
logging_config = config["logging"]
CHECKPOINT_FREQ = logging_config["CHECKPOINT_FREQ"] # How many steps to wait before making a checkpoint
WEBHOOK_URL = logging_config["WEBHOOK_URL"]

# --- Randomization Seeds ---
seeds = config["seeds"]
torch.manual_seed(seeds["TORCH_SEED"])
np.random.seed(seeds["NP_SEED"])

# --- Path Configs ---
paths = config["paths"]
DATA_PATH = paths["DATA_PATH"]

# --- Misc Configs ---
tokens = np.memmap(filename=DATA_PATH, dtype="uint16", mode="r", shape=(30000000269,))

torch.set_float32_matmul_precision("high")

print(torch.cuda.is_available())
device = torch.device("cuda")

# Create checkpoint folder
os.makedirs("Checkpoints", exist_ok=True)

# Initialize the model (randomly)
raw_model = SLM(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_HEADS, NUM_LAYERS, SEQ_LEN).to(device)
model = torch.compile(raw_model) if COMPILE else raw_model

# Loss function to use, cross entropy (NLL) grades the token probability distribution
criterion = nn.CrossEntropyLoss()
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = AdamW(
    [
        {"params": [p for p in trainable if p.ndim >= 2], "weight_decay": 0.1}, 
        {"params": [p for p in trainable if p.ndim < 2], "weight_decay": 0.0}, # No decay on bias
    ],
    lr= MAX_LR,
    betas= (0.9,0.95),
    eps= 1e-8,
)

# Scheduler
warmup_steps = int(NUM_SCH_ITERS * WARMUP_FRAC)
lin_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=1/warmup_steps, total_iters=warmup_steps)
cos_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_SCH_ITERS - warmup_steps, eta_min=MIN_LR)
scheduler = optim.lr_scheduler.SequentialLR(optimizer, [lin_sched, cos_sched], milestones=[warmup_steps])

try:
    requests.post(WEBHOOK_URL, json={"content": "Starting pretraining..."}, timeout=60)
except:
    pass

cur_loss = 0
prev_loss = 0
path_index = 0 # Checkpoint path index
model.train() # Put the model in training mode
for i in range(NUM_ITERS):
    # Get training sequences randomly
    starts = torch.randint(len(tokens) - SEQ_LEN - 1, (MICRO_BATCH_SIZE,))
    x = torch.stack([torch.tensor(tokens[i : i + SEQ_LEN].astype("int64")) for i in starts]).to(device) # Input data
    y = torch.stack([torch.tensor(tokens[i + 1 : i + SEQ_LEN + 1].astype("int64")) for i in starts]).to(device) # Expected result

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        y_pred = model(x) # Have the model predict the next token on all samples
        loss = criterion(y_pred.view(-1, VOCAB_SIZE), y.view(-1)) # Grade the model's probability distribution
    
    cur_loss += loss.item() # Keep track of the running loss

    loss = loss / (BATCH_SIZE / MICRO_BATCH_SIZE)
    loss.backward() # Calculate the gradients

    if (i+1) % (BATCH_SIZE / MICRO_BATCH_SIZE) == 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
        optimizer.step() # Step in the direction opposite to the gradients (steepest descent)
        scheduler.step()
        optimizer.zero_grad()
    
    # Make model checkpoint
    path = ["Checkpoints/Pretrained_SLM0.pth", "Checkpoints/Pretrained_SLM1.pth"]
    if (i+1) % (int(CHECKPOINT_FREQ * NUM_ITERS)) == 0:
        if prev_loss != 0 and cur_loss/(CHECKPOINT_FREQ*NUM_ITERS) - prev_loss/(CHECKPOINT_FREQ*NUM_ITERS) > .3:
            try:
                requests.post(WEBHOOK_URL, json={"content": f"Run stopped, loss increased.Current Loss: {cur_loss/(CHECKPOINT_FREQ*NUM_ITERS):.4f}"}, timeout=60)
            except:
                pass
            print("Run stopped, loss increased.")
            sys.exit()
        torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": i + 1, "config": config,}, path[path_index])
        path_index = 1-path_index
        prev_loss = cur_loss
        print(f"{i/NUM_ITERS*100:.2f}% Complete. Current Loss: {cur_loss/(CHECKPOINT_FREQ*NUM_ITERS):.4f}")
        peak = torch.cuda.max_memory_allocated()
        free, total = torch.cuda.mem_get_info()
        try:
            requests.post(WEBHOOK_URL, json={"content": f"{i/NUM_ITERS*100:.2f}% Complete. Memory used: {peak*100/total:.2f}%. Gradient Norm: {grad_norm:.4f}. Current Loss: {cur_loss/(CHECKPOINT_FREQ*NUM_ITERS):.4f}"}, timeout=60)
        except:
            pass
        cur_loss = 0

torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": i + 1, "config": config,}, "Checkpoints/Pretrained_SLM_Complete.pth")
try:
    requests.post(WEBHOOK_URL, json={"content": "Completed pretraining..."}, timeout=60)
except:
    pass