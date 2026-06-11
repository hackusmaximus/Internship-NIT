import torch
from model import Mcformer

model = Mcformer(n_items=1000, n_cates=100)

B, L = 4, 20

item_dummy   = lambda: torch.randint(1, 1000, (B, L))
cate_dummy   = lambda: torch.randint(1, 100,  (B, L))
action_dummy = lambda: torch.randint(1, 5,    (B, L))  # actions are 1-4
hour_dummy   = lambda: torch.randint(0, 24,   (B, L))
ti           = lambda: torch.rand(B, L)

logits = model(
    item_dummy(),   item_dummy(),    # item_seq, item_seq_s
    cate_dummy(),   cate_dummy(),    # cate_seq, cate_seq_s
    action_dummy(), action_dummy(),  # action_seq, action_seq_s
    hour_dummy(),   hour_dummy(),    # hour_seq, hour_seq_s
    ti(),           ti(),            # time_interval, time_interval_s
)
print("Output shape:", logits.shape)
print("Model OK")