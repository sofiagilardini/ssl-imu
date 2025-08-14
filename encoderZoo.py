import torch
import torch.nn as nn
import torch.nn.functional as F

# --- GRU Encoder ---- # 


class GRUEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=False)
        self.output_dim = hidden_dim

    def forward(self, x):
        out, _ = self.rnn(x)  # (batch, seq_len, hidden_dim)
        return out

# ---- BiGRU ---- #

class BiGRUEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(1, 1, input_dim))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True) 
        self.norm = nn.LayerNorm(hidden_dim*2)
        self.dropout = nn.Dropout(0.3)
        self.output_dim = hidden_dim * 2 
    
    def forward(self, x):

        x = self.input_proj(x)
        rnn_out, _ = self.rnn(x)
        rnn_out = self.norm(rnn_out)
        rnn_out = self.dropout(rnn_out)
        return rnn_out

# ----- BiLSTM Encoder --- #

class BiLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(1, 1, input_dim))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(0.3)
        self.output_dim = hidden_dim * 2

    def forward(self, x):
        x = self.input_proj(x)
        rnn_out, _ = self.rnn(x)
        rnn_out = self.norm(rnn_out)
        rnn_out = self.dropout(rnn_out)
        return rnn_out

# ------ 1D CNN Encoder ------

class CNNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.output_dim = hidden_dim

    def forward(self, x):
        # x: (batch, seq_len, input_dim) → transpose to (batch, input_dim, seq_len)
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        # x: (batch, hidden_dim, seq_len) → transpose back
        x = x.transpose(1, 2)

        
        return x  # (batch, seq_len, hidden_dim)


# ----- Temporal Convolutional Network (TCN) -----

class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, 
                               padding=(kernel_size - 1) * dilation, dilation=dilation)
        self.relu = nn.ReLU()
        self.net = nn.Sequential(self.conv1, self.relu)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        out = self.net(x)
        out = out[..., :x.size(2)]  # crop to match input length
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_levels=3, kernel_size=3):
        super().__init__()
        layers = []
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = input_dim if i == 0 else hidden_dim
            layers.append(TemporalBlock(in_ch, hidden_dim, kernel_size, dilation))
        self.network = nn.Sequential(*layers)
        self.output_dim = hidden_dim

    def forward(self, x):
        x = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        out = self.network(x)
        return out.transpose(1, 2)  # (batch, seq_len, hidden_dim)


# ---- General MaskedPretrainModel --- # 


class MaskedPretrain(nn.Module):
    def __init__(self, encoder, input_dim, hidden_dim):
        super().__init__()
        self.encoder = encoder(input_dim, hidden_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, input_dim))
        encoder_out_dim = getattr(self.encoder, 'output_dim', hidden_dim)
        self.reconstruction_head = nn.Linear(encoder_out_dim, input_dim)
        # self.reconstruction_head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, mask):
        x_masked = torch.where(mask, self.mask_token, x)
        
        encoded = self.encoder(x_masked)

        return self.reconstruction_head(encoded)
    

