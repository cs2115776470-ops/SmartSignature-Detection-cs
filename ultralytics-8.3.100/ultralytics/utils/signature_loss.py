# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Loss functions for signature verification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for signature verification.
    
    Minimizes distance between positive pairs and maximizes distance between negative pairs.
    """

    def __init__(self, margin=1.0):
        """
        Initialize contrastive loss.

        Args:
            margin (float): Margin for negative pairs. Positive pairs should have distance < margin,
                           negative pairs should have distance >= margin.
        """
        super().__init__()
        self.margin = margin

    def forward(self, embedding1, embedding2, labels):
        """
        Compute contrastive loss.

        Args:
            embedding1 (torch.Tensor): Embeddings from first signature, shape [B, D].
            embedding2 (torch.Tensor): Embeddings from second signature, shape [B, D].
            labels (torch.Tensor): Labels (1 for positive pairs, 0 for negative pairs), shape [B].

        Returns:
            (torch.Tensor): Contrastive loss scalar.
        """
        # Ensure inputs have matching batch dimensions
        batch_size = embedding1.size(0)
        if embedding2.size(0) != batch_size:
            raise ValueError(
                f"Batch size mismatch: embedding1 has {batch_size} samples, "
                f"embedding2 has {embedding2.size(0)} samples"
            )
        if labels.size(0) != batch_size:
            raise ValueError(
                f"Batch size mismatch: embeddings have {batch_size} samples, "
                f"labels has {labels.size(0)} samples"
            )
        
        # Ensure labels are 1D
        if labels.dim() > 1:
            labels = labels.squeeze()
        
        # Compute Euclidean distance between pairs
        distances = F.pairwise_distance(embedding1, embedding2, p=2)
        
        # Ensure distances has correct shape [B]
        if distances.dim() > 1:
            distances = distances.squeeze()
        
        # Ensure shapes match
        if distances.size(0) != batch_size:
            raise ValueError(
                f"Distance shape mismatch: distances has {distances.size(0)} elements, "
                f"expected {batch_size}"
            )

        # Loss for positive pairs (should be close)
        pos_mask = labels == 1
        # Ensure mask and distances have matching dimensions
        if pos_mask.dim() > 1:
            pos_mask = pos_mask.squeeze()
        
        if pos_mask.size(0) != distances.size(0):
            raise ValueError(
                f"Mask shape mismatch: pos_mask has shape {pos_mask.shape}, "
                f"distances has shape {distances.shape}"
            )
        
        pos_loss = (distances[pos_mask] ** 2).sum() if pos_mask.any() else torch.tensor(0.0, device=embedding1.device)

        # Loss for negative pairs (should be far apart, but clamped)
        neg_mask = labels == 0
        if neg_mask.dim() > 1:
            neg_mask = neg_mask.squeeze()
        
        if neg_mask.size(0) != distances.size(0):
            raise ValueError(
                f"Mask shape mismatch: neg_mask has shape {neg_mask.shape}, "
                f"distances has shape {distances.shape}"
            )
        
        neg_loss = (torch.clamp(self.margin - distances[neg_mask], min=0.0) ** 2).sum() if neg_mask.any() else torch.tensor(0.0, device=embedding1.device)

        # Total loss
        loss = (pos_loss + neg_loss) / max(batch_size, 1)
        return loss


class TripletLoss(nn.Module):
    """
    Triplet loss for signature verification.
    
    Uses anchor, positive, and negative samples to learn embeddings where:
    - Anchor and positive (same person) are close
    - Anchor and negative (different person) are far apart
    """

    def __init__(self, margin=1.0):
        """
        Initialize triplet loss.

        Args:
            margin (float): Minimum margin between anchor-negative and anchor-positive distances.
        """
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss.

        Args:
            anchor (torch.Tensor): Anchor embeddings, shape [B, D].
            positive (torch.Tensor): Positive embeddings (same person as anchor), shape [B, D].
            negative (torch.Tensor): Negative embeddings (different person), shape [B, D].

        Returns:
            (torch.Tensor): Triplet loss scalar.
        """
        # Compute distances
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)

        # Triplet loss: maximize margin between pos and neg distances
        loss = torch.clamp(pos_dist - neg_dist + self.margin, min=0.0).mean()
        return loss


class SignatureVerificationLoss(nn.Module):
    """
    Combined loss for signature verification training.
    
    Can use either contrastive loss or triplet loss.
    """

    def __init__(self, loss_type="contrastive", margin=1.0, embedding_weight=1.0):
        """
        Initialize signature verification loss.

        Args:
            loss_type (str): 'contrastive' or 'triplet'.
            margin (float): Margin for the loss function.
            embedding_weight (float): Weight for embedding loss relative to detection loss.
        """
        super().__init__()
        self.loss_type = loss_type
        self.embedding_weight = embedding_weight

        if loss_type == "contrastive":
            self.embedding_loss_fn = ContrastiveLoss(margin=margin)
        elif loss_type == "triplet":
            self.embedding_loss_fn = TripletLoss(margin=margin)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def forward(self, embedding1, embedding2, labels, detection_loss=None):
        """
        Compute signature verification loss.

        Args:
            embedding1 (torch.Tensor): Embeddings from first signature, shape [B, D].
            embedding2 (torch.Tensor): Embeddings from second signature, shape [B, D].
            labels (torch.Tensor): Labels (1 for positive pairs, 0 for negative pairs), shape [B].
            detection_loss (torch.Tensor, optional): Detection loss if available.

        Returns:
            (dict): Dictionary containing loss components.
        """
        if self.loss_type == "contrastive":
            embed_loss = self.embedding_loss_fn(embedding1, embedding2, labels)
        else:  # triplet - requires different input format
            # For triplet, we need anchor, positive, negative
            # Here we assume embedding1=anchor, embedding2=positive, and we need to generate negative
            # This is a simplified version - full implementation would need proper triplet sampling
            pos_mask = labels == 1
            if pos_mask.any():
                # Use negative pairs as negatives
                neg_mask = labels == 0
                if neg_mask.any():
                    anchor = embedding1[pos_mask]
                    positive = embedding2[pos_mask]
                    # Sample negative from negative pairs
                    neg_idx = torch.randint(0, neg_mask.sum().item(), (anchor.size(0),))
                    negative = embedding2[neg_mask][neg_idx]
                    embed_loss = self.embedding_loss_fn(anchor, positive, negative)
                else:
                    embed_loss = torch.tensor(0.0, device=embedding1.device)
            else:
                embed_loss = torch.tensor(0.0, device=embedding1.device)

        total_loss = embed_loss * self.embedding_weight

        if detection_loss is not None:
            total_loss = total_loss + detection_loss

        return {
            "loss": total_loss,
            "embed_loss": embed_loss,
            "det_loss": detection_loss if detection_loss is not None else torch.tensor(0.0, device=embedding1.device),
        }

