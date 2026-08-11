import torch
import torch.nn.functional as F
import torch.distributed as dist

class FeatureMemoryBank:

    def __init__(self, nclass: int, feat_dim: int, momentum: float = 0.999, device: str = 'cuda'):
        self.nclass = nclass
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.device = device

        self.prototypes = torch.zeros(nclass, feat_dim, device=device)

        self.initialized = torch.zeros(nclass, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor,
               is_distributed: bool = False) -> None:

        features = features.detach()

        fH, fW = features.shape[2], features.shape[3]
        if labels.shape[1] != fH or labels.shape[2] != fW:
            labels_ds = F.interpolate(
                labels.float().unsqueeze(1), size=(fH, fW), mode='nearest'
            ).squeeze(1).long()
        else:
            labels_ds = labels

        B, D = features.shape[0], features.shape[1]
        features_flat = features.permute(0, 2, 3, 1).reshape(-1, D)   # (B*fH*fW, D)
        features_flat = F.normalize(features_flat, dim=1)
        labels_flat = labels_ds.reshape(-1)                            # (B*fH*fW,)

        for cls in range(self.nclass):
            mask = (labels_flat == cls)
            if mask.sum() == 0:
                continue

            cls_feat = features_flat[mask].mean(0)  # (D,)

            if is_distributed and dist.is_initialized():
                # Average feature across all GPUs
                dist.all_reduce(cls_feat, op=dist.ReduceOp.SUM)
                cls_feat = cls_feat / dist.get_world_size()

            cls_feat = F.normalize(cls_feat, dim=0)

            if not self.initialized[cls]:
                self.prototypes[cls] = cls_feat
                self.initialized[cls] = True
            else:
                self.prototypes[cls] = (
                    self.momentum * self.prototypes[cls]
                    + (1.0 - self.momentum) * cls_feat
                )
                self.prototypes[cls] = F.normalize(self.prototypes[cls], dim=0)

    @torch.no_grad()
    def compute_weights(
        self,
        features: torch.Tensor,
        pseudo_labels: torch.Tensor,
        ignore_index: int = 255,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        features = features.detach()
        B, D, fH, fW = features.shape

        if pseudo_labels.shape[1] != fH or pseudo_labels.shape[2] != fW:
            labels_ds = F.interpolate(
                pseudo_labels.float().unsqueeze(1), size=(fH, fW), mode='nearest'
            ).squeeze(1).long()
        else:
            labels_ds = pseudo_labels

        features_flat = features.permute(0, 2, 3, 1).reshape(-1, D)
        features_norm = F.normalize(features_flat, dim=1)              # (B*fH*fW, D)
        labels_flat = labels_ds.reshape(-1)                            # (B*fH*fW,)

        weights_flat = torch.zeros(B * fH * fW, device=features.device)

        for cls in range(self.nclass):
            mask = (labels_flat == cls)
            if mask.sum() == 0:
                continue

            if not self.initialized[cls]:

                weights_flat[mask] = 0.5
                continue

            cls_feats = features_norm[mask]                            # (N, D)
            proto = self.prototypes[cls].unsqueeze(0)                  # (1, D)

            # Cosine similarity ∈ [-1, 1]; map to [0, 1]
            sim = (cls_feats * proto).sum(dim=1)                       # (N,)
            sim = (sim + 1.0) / 2.0                                    # [0, 1]

            if temperature != 1.0:
                sim = sim ** (1.0 / temperature)

            weights_flat[mask] = sim

        weights_flat[labels_flat == ignore_index] = 0.0

        weights = weights_flat.reshape(B, 1, fH, fW)
        if pseudo_labels.shape[1] != fH or pseudo_labels.shape[2] != fW:
            weights = F.interpolate(
                weights, size=(pseudo_labels.shape[1], pseudo_labels.shape[2]),
                mode='bilinear', align_corners=True
            )
        return weights.squeeze(1)                                      # (B, H, W)

    def inter_class_similarity(self) -> float:
        init = self.prototypes[self.initialized]
        if len(init) < 2:
            return 0.0
        sim = init @ init.T                                            # (C, C)
        eye = torch.eye(len(init), dtype=torch.bool, device=self.device)
        return sim[~eye].mean().item()

    def num_initialized(self) -> int:
        return int(self.initialized.sum().item())