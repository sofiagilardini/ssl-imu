import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMFinetuneHead(nn.Module):
    # F is [8, 32] previous were [32, 64]
    def __init__(self, input_dim, hidden_dims=[8,32], output_dim=6):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_dims[0], batch_first=True)
        self.lstm2 = nn.LSTM(hidden_dims[0], hidden_dims[1], batch_first=True)
        self.head = nn.Linear(hidden_dims[1], output_dim)
    
    def forward(self, x):
        # x is the output from the encoder (batch, seq_len, hidden_dim)

        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)

        return self.head(x)


    

# --- general finetuning model ---- #

class FineTuningModel(nn.Module):

    def __init__(self, encoder, finetune_head):
        super().__init__()
        self.encoder = encoder
        self.finetune_head = finetune_head
    

    def forward(self, x):
        # x : (batch_size, seq_len, encoder_output_dim)
        # print("MaskedPretrain input shape:", x.shape)
        z = self.encoder(x)
        y_hat = self.finetune_head(z)
        return y_hat