import math
import torch
import torch.nn as nn


# ============================================================
# HydroGRAF Forecasting Model (Paper-Aligned Implementation)
# ============================================================

class HydroGRAF(nn.Module):
    """
    HydroGRAF model aligned with paper figure:

    Input Embedding → GCN Stack → LSTM Encoder →
    Masked Attention → Forecast Output

    Inputs:
        X_seq: (B, T, N, F)
        Af, As, Adir: adjacency matrices
        attn_mask: (N, N) boolean mask
    Outputs:
        y_hat: (B, N)
        attn:  (B, N, N)
        alpha: scalar fusion weight
    """

    def __init__(
        self,
        nfeat,
        n_nodes,
        gcn_hidden=32,
        lstm_hidden=64,
        attn_dim=32,
        dropout=0.1
    ):
        super().__init__()

        self.N = n_nodes

        # =============================
        # Graph Fusion Parameter (α)
        # =============================
        self.alpha = nn.Parameter(torch.tensor(0.0))

        # =============================
        # Input Embedding (H^0)
        # =============================
        self.input_proj = nn.Linear(nfeat, gcn_hidden)

        # =============================
        # GCN Stack (2-layer)
        # H^(g) = ReLU(A H W)
        # =============================
        self.gcn1 = nn.Linear(gcn_hidden, gcn_hidden)
        self.gcn2 = nn.Linear(gcn_hidden, gcn_hidden)

        # =============================
        # LSTM Encoder
        # =============================
        self.lstm = nn.LSTM(
            input_size=gcn_hidden,
            hidden_size=lstm_hidden,
            batch_first=True
        )

        # =============================
        # Masked Attention
        # =============================
        self.Wq = nn.Linear(lstm_hidden, attn_dim)
        self.Wk = nn.Linear(lstm_hidden, attn_dim)
        self.Wv = nn.Linear(lstm_hidden, attn_dim)

        # =============================
        # Output Layer
        # =============================
        self.out = nn.Linear(attn_dim, 1)

        self.dropout = nn.Dropout(dropout)

    # ============================================================
    # Graph Fusion (A = αA_func + (1-α)A_shape ⊙ A_dir)
    # ============================================================
    def normalize_graph(self, Af, As, Adir):
        alpha = torch.sigmoid(self.alpha)

        A = alpha * Af + (1 - alpha) * As
        A = A * (Adir > 0).float()

        # Row normalization
        row_sum = A.sum(1, keepdim=True)
        row_sum[row_sum == 0] = 1.0
        A = A / row_sum

        # Self-loop
        A = A + 0.1 * torch.eye(A.shape[0], device=A.device)

        return A, alpha

    # ============================================================
    # GCN Block
    # ============================================================
    def gcn_forward(self, X, A):
        """
        X: (B, T, N, H)
        """
        H = torch.relu(torch.einsum("ij,btjh->btih", A, self.gcn1(X)))
        H = torch.relu(torch.einsum("ij,btjh->btih", A, self.gcn2(H)))
        return H

    # ============================================================
    # Forward Pass
    # ============================================================
    def forward(self, X_seq, Af, As, Adir, attn_mask):
        B, T, N, F = X_seq.shape

        # =============================
        # Graph Fusion
        # =============================
        A, alpha = self.normalize_graph(Af, As, Adir)

        # =============================
        # Input Embedding
        # =============================
        H = self.input_proj(X_seq)

        # =============================
        # GCN Stack
        # =============================
        H = self.gcn_forward(H, A)
        H = self.dropout(H)

        # =============================
        # LSTM Encoder
        # =============================
        H = H.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        H_lstm, _ = self.lstm(H)

        # Last timestep
        H_last = H_lstm[:, -1].view(B, N, -1)

        # =============================
        # Masked Attention
        # =============================
        Q = self.Wq(H_last)
        K = self.Wk(H_last)
        V = self.Wv(H_last)

        logits = torch.einsum("bih,bjh->bij", Q, K) / math.sqrt(Q.shape[-1])

        # Apply hydrological mask
        big_neg = torch.finfo(logits.dtype).min
        mask = attn_mask.unsqueeze(0).expand(B, -1, -1)
        logits = torch.where(mask, logits, torch.full_like(logits, big_neg))

        attn = torch.softmax(logits, dim=-1)

        # Context aggregation
        C = torch.einsum("bij,bjh->bih", attn, V)

        # =============================
        # Forecast Output
        # Residual-style correction
        # =============================
        y_hat = self.out(self.dropout(C)).squeeze(-1)

        return y_hat, attn, alpha