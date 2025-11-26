
"""Signature verification head modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv
from .head import Detect


class SignatureEmbeddingHead(nn.Module):
    """Embedding head for signature verification, outputs feature vectors for signature matching."""

    def __init__(self, in_channels, embed_dim=128):
        """
        Initialize signature embedding head.

        Args:
            in_channels (int): Input channel dimension from detection head.
            embed_dim (int): Output embedding dimension (128 or 256 recommended).
        """
        super().__init__()
        self.embed_dim = embed_dim
        # Global average pooling + MLP for embedding
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // 2)
        self.fc2 = nn.Linear(in_channels // 2, embed_dim)
        self.bn1 = nn.BatchNorm1d(in_channels // 2)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        """
        Extract embedding from feature maps.

        Args:
            x (torch.Tensor): Feature maps from detection head, shape [B, C, H, W].

        Returns:
            (torch.Tensor): Normalized embedding vectors, shape [B, embed_dim].
        """
        # Global average pooling
        x = self.global_pool(x).view(x.size(0), -1)  # [B, C]
        # MLP
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)
        # L2 normalization for contrastive learning
        x = F.normalize(x, p=2, dim=1)
        return x


class DetectWithEmbedding(Detect):
    """
    YOLO Detect head with embedding output for signature verification.

    Extends the standard Detect head to also output embedding vectors for each detected signature region.
    """

    def __init__(self, nc=80, embed_dim=128, ch=()):
        """
        Initialize detection head with embedding.

        Args:
            nc (int): Number of classes.
            embed_dim (int): Embedding dimension for signature verification (128 or 256).
            ch (tuple): Channel dimensions from different detection layers.
        """
        super().__init__(nc, ch)
        self.embed_dim = embed_dim
        
        # Embedding head for each detection layer
        c_embed = max(ch[0] // 2, 64)  # intermediate channels for embedding
        self.embed_conv = nn.ModuleList(
            nn.Sequential(
                Conv(x, c_embed, 3),
                Conv(c_embed, c_embed, 3),
                Conv(c_embed, embed_dim, 1)
            ) for x in ch
        )

    def forward(self, x):
        """
        Forward pass returning detection outputs and embeddings.

        Args:
            x (List[torch.Tensor]): Feature maps from different detection layers.

        Returns:
            (tuple): If training, returns (detection_outputs, embeddings).
                    If inference, returns detection results.
        """
        # Standard detection forward
        detection_out = []
        embeddings = []
        
        for i in range(self.nl):
            # Ensure x[i] is a tensor
            if not isinstance(x[i], torch.Tensor):
                raise TypeError(f"x[{i}] must be a torch.Tensor, got {type(x[i])}")
            
            # Detection outputs (bbox + cls)
            cv2_out = self.cv2[i](x[i])
            cv3_out = self.cv3[i](x[i])
            
            # Ensure outputs are tensors before concatenation
            if not isinstance(cv2_out, torch.Tensor):
                raise TypeError(f"cv2[{i}] output must be a torch.Tensor, got {type(cv2_out)}")
            if not isinstance(cv3_out, torch.Tensor):
                raise TypeError(f"cv3[{i}] output must be a torch.Tensor, got {type(cv3_out)}")
            
            # Concatenate along channel dimension (dim=1)
            det = torch.cat((cv2_out, cv3_out), dim=1)
            detection_out.append(det)
            
            # Embedding extraction
            emb = self.embed_conv[i](x[i])
            embeddings.append(emb)
        
        if self.training:
          
            return detection_out, embeddings
        
       
        y = self._inference(detection_out)
        return y if self.export else (y, detection_out, embeddings)

