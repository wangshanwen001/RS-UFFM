
from functools import partial
import math
import logging
from typing import Sequence, Tuple, Union, Callable

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

from .dinov2 import (
    named_apply,
    BlockChunk,
    init_weights_vit_timm,
)
from .dinov2_layers import (
    Mlp,
    PatchEmbed,
    SwiGLUFFNFused,
    MemEffAttention,
    NestedTensorBlock as Block,
)


logger = logging.getLogger("dinov3")


def make_rope_positions(
    seq_len: int,
    n_heads: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build 1D Rotary Position Embedding (RoPE) cos/sin tables.
    Kept for reference / backward compatibility.
    """
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    angles = t[:, None] * freqs[None, :]
    cos = angles.cos()
    sin = angles.sin()
    return cos, sin


def make_2d_rope_positions(
    patch_h: int,
    patch_w: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build 2D Rotary Position Embedding (RoPE) cos/sin tables.

    Splits head_dim into two halves:
      - first half:  row (vertical)   position encoding
      - second half: col (horizontal) position encoding

    Returns:
        cos_h, sin_h: (patch_h, head_dim//2) for row positions
        cos_w, sin_w: (patch_w, head_dim//2) for col positions
    """
    half_dim = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half_dim, 2, device=device).float() / half_dim))

    # Row (height) positions
    t_h = torch.arange(patch_h, device=device).float()
    angles_h = t_h[:, None] * freqs[None, :]
    cos_h = angles_h.cos()
    sin_h = angles_h.sin()

    # Col (width) positions
    t_w = torch.arange(patch_w, device=device).float()
    angles_w = t_w[:, None] * freqs[None, :]
    cos_w = angles_w.cos()
    sin_w = angles_w.sin()

    return cos_h, sin_h, cos_w, sin_w


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Apply 1D rotary position embeddings to a tensor of shape (B, H, N, D).
    Kept for reference / backward compatibility.
    """
    B, H, N, D = x.shape
    half = D // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos = cos[:N, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:N, :].unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def apply_2d_rope(
    x: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    patch_h: int,
    patch_w: int,
    num_prefix_tokens: int = 0,
) -> torch.Tensor:
    """
    Apply 2D rotary position embeddings.

    Args:
        x:                  (B, H, N, D) input tensor (Q or K)
        cos_h, sin_h:       (patch_h, half_dim) row position tables
        cos_w, sin_w:       (patch_w, half_dim) col position tables
        patch_h, patch_w:   2D patch grid dimensions
        num_prefix_tokens:  number of leading tokens (cls + registers)
                            that do NOT receive 2D position encoding.

    Returns:
        Tensor of shape (B, H, N, D) with 2D RoPE applied.

    How it works:
      • The first `num_prefix_tokens` tokens are left unchanged (no RoPE).
      • The remaining N - num_prefix_tokens tokens correspond to a
        flattened (patch_h, patch_w) grid.  We reshape them to 2D,
        apply row-RoPE to the first half of head_dim and col-RoPE to
        the second half, then flatten back.
    """
    B, H, N, D = x.shape
    half = D // 2

    if num_prefix_tokens >= N:
        return x

    # Split prefix (unchanged) and patch tokens (2D RoPE)
    x_prefix = x[:, :, :num_prefix_tokens, :]          # (B, H, P, D)
    x_patch  = x[:, :, num_prefix_tokens:, :]           # (B, H, N-P, D)

    # Reshape patch tokens to 2D grid: (B, H, pH, pW, D)
    num_patch = N - num_prefix_tokens
    assert num_patch == patch_h * patch_w, \
        f"num_patch={num_patch} != patch_h*patch_w={patch_h*patch_w}"
    x_2d = x_patch.reshape(B, H, patch_h, patch_w, D)

    # Split head_dim into row-half and col-half
    x_h = x_2d[..., :half]    # (B, H, pH, pW, D/2)
    x_w = x_2d[..., half:]    # (B, H, pH, pW, D/2)

    # Apply row RoPE along the height dimension
    # cos_h: (pH, D/4) → broadcast to (1, 1, pH, 1, D/4)
    quarter = half // 2
    cos_h_b = cos_h.unsqueeze(0).unsqueeze(1).unsqueeze(3)  # (1,1,pH,1,D/4)
    sin_h_b = sin_h.unsqueeze(0).unsqueeze(1).unsqueeze(3)
    x_h1 = x_h[..., :quarter]
    x_h2 = x_h[..., quarter:]
    x_h_rot = torch.cat([x_h1 * cos_h_b - x_h2 * sin_h_b,
                          x_h1 * sin_h_b + x_h2 * cos_h_b], dim=-1)

    # Apply col RoPE along the width dimension
    cos_w_b = cos_w.unsqueeze(0).unsqueeze(1).unsqueeze(2)  # (1,1,1,pW,D/4)
    sin_w_b = sin_w.unsqueeze(0).unsqueeze(1).unsqueeze(2)
    x_w1 = x_w[..., :quarter]
    x_w2 = x_w[..., quarter:]
    x_w_rot = torch.cat([x_w1 * cos_w_b - x_w2 * sin_w_b,
                          x_w1 * sin_w_b + x_w2 * cos_w_b], dim=-1)

    # Combine row and col halves
    x_2d_rot = torch.cat([x_h_rot, x_w_rot], dim=-1)  # (B, H, pH, pW, D)

    # Flatten back
    x_patch_rot = x_2d_rot.reshape(B, H, num_patch, D)

    # Re-combine with prefix
    return torch.cat([x_prefix, x_patch_rot], dim=2)


class RoPEMemEffAttention(MemEffAttention):
    """
    Memory-efficient attention with **2D** Rotary Position Embeddings (DINOv3).

    Replaces the original 1D RoPE with a proper 2D variant that respects
    the patch grid layout, which is critical for semantic segmentation.

    Falls back to plain attention when xFormers is not available.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 1D RoPE caches (kept for reference, no longer used)
        self._rope_cos = None
        self._rope_sin = None
        self._rope_seq_len = None
        # 2D RoPE caches (new)
        self._rope_cos_h = None
        self._rope_sin_h = None
        self._rope_cos_w = None
        self._rope_sin_w = None
        self._rope_patch_h = None
        self._rope_patch_w = None

    def set_patch_grid(self, patch_h: int, patch_w: int, device: torch.device):
        """
        Set the 2D patch grid dimensions and pre-compute 2D RoPE tables.
        Must be called before forward() whenever the input size changes.
        """
        if (self._rope_patch_h == patch_h
                and self._rope_patch_w == patch_w
                and self._rope_cos_h is not None):
            return
        head_dim = int(self.scale ** (-2))
        cos_h, sin_h, cos_w, sin_w = make_2d_rope_positions(
            patch_h, patch_w, head_dim, device
        )
        self._rope_cos_h = cos_h
        self._rope_sin_h = sin_h
        self._rope_cos_w = cos_w
        self._rope_sin_w = sin_w
        self._rope_patch_h = patch_h
        self._rope_patch_w = patch_w

    def _build_rope(self, seq_len: int, device: torch.device):
        """Legacy 1D RoPE builder — kept so old code paths don't crash."""
        if self._rope_seq_len == seq_len and self._rope_cos is not None:
            return
        head_dim = int(self.scale ** (-2))
        cos, sin = make_rope_positions(seq_len, self.num_heads, head_dim, device)
        self._rope_cos = cos
        self._rope_sin = sin
        self._rope_seq_len = seq_len

    def forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        q = q.transpose(1, 2)   # (B, H, N, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # ── Apply 2D RoPE (preferred) if patch grid has been set ──────
        if self._rope_cos_h is not None:
            num_prefix = N - self._rope_patch_h * self._rope_patch_w
            q = apply_2d_rope(
                q, self._rope_cos_h, self._rope_sin_h,
                self._rope_cos_w, self._rope_sin_w,
                self._rope_patch_h, self._rope_patch_w,
                num_prefix_tokens=num_prefix,
            )
            k = apply_2d_rope(
                k, self._rope_cos_h, self._rope_sin_h,
                self._rope_cos_w, self._rope_sin_w,
                self._rope_patch_h, self._rope_patch_w,
                num_prefix_tokens=num_prefix,
            )
        else:
            # Fallback to 1D RoPE if set_patch_grid was never called
            self._build_rope(N, x.device)
            q = apply_rope(q, self._rope_cos, self._rope_sin)
            k = apply_rope(k, self._rope_cos, self._rope_sin)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DinoV3VisionTransformer(nn.Module):
    """
    DINOv3 ViT backbone — same API as the DINOv2 backbone.

    Differences from DINOv2:
      - RoPE instead of absolute pos_embed (no pos_embed parameter)
      - patch_size = 16
      - 4 register tokens by default
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        drop_path_uniform=False,
        init_values=1.0,
        embed_layer=PatchEmbed,
        act_layer=nn.GELU,
        block_fn=Block,
        ffn_layer="mlp",
        block_chunks=0,
        num_register_tokens=4,
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 1
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens

        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        assert num_register_tokens >= 0
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens
            else None
        )

        if drop_path_uniform:
            dpr = [drop_path_rate] * depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        if ffn_layer == "mlp":
            logger.info("using MLP layer as FFN")
            ffn_layer = Mlp
        elif ffn_layer == "swiglufused" or ffn_layer == "swiglu":
            logger.info("using SwiGLU layer as FFN")
            ffn_layer = SwiGLUFFNFused
        elif ffn_layer == "identity":
            logger.info("using Identity layer as FFN")
            def f(*args, **kwargs):
                return nn.Identity()
            ffn_layer = f
        else:
            raise NotImplementedError

        blocks_list = [
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_layer,
                init_values=init_values,
                attn_class=RoPEMemEffAttention,
            )
            for i in range(depth)
        ]

        if block_chunks > 0:
            self.chunked_blocks = True
            chunked_blocks = []
            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                chunked_blocks.append([nn.Identity()] * i + blocks_list[i : i + chunksize])
            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])
        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.cls_token, std=1e-6)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)
        named_apply(init_weights_vit_timm, self)

    def _set_rope_patch_grid(self, patch_h: int, patch_w: int, device: torch.device):
        """Propagate the 2D patch grid dimensions to every RoPEMemEffAttention."""
        for module in self.modules():
            if isinstance(module, RoPEMemEffAttention):
                module.set_patch_grid(patch_h, patch_w, device)

    def prepare_tokens_with_masks(self, x, masks=None):
        B, nc, w, h = x.shape
        # Set 2D RoPE grid before any attention computation
        self._set_rope_patch_grid(h // self.patch_size, w // self.patch_size, x.device)
        x = self.patch_embed(x)
        if masks is not None:
            x = torch.where(
                masks.unsqueeze(-1),
                self.mask_token.to(x.dtype).unsqueeze(0),
                x,
            )

        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)

        if self.register_tokens is not None:
            x = torch.cat(
                (
                    x[:, :1],
                    self.register_tokens.expand(x.shape[0], -1, -1),
                    x[:, 1:],
                ),
                dim=1,
            )

        return x

    def forward_features_list(self, x_list, masks_list):
        x = [self.prepare_tokens_with_masks(x, masks) for x, masks in zip(x_list, masks_list)]
        for blk in self.blocks:
            x = blk(x)

        all_x = x
        output = []
        for x, masks in zip(all_x, masks_list):
            x_norm = self.norm(x)
            output.append({
                "x_norm_clstoken": x_norm[:, 0],
                "x_norm_regtokens": x_norm[:, 1 : self.num_register_tokens + 1],
                "x_norm_patchtokens": x_norm[:, self.num_register_tokens + 1 :],
                "x_prenorm": x,
                "masks": masks,
            })
        return output

    def forward_features(self, x, masks=None):
        if isinstance(x, list):
            return self.forward_features_list(x, masks)

        x = self.prepare_tokens_with_masks(x, masks)
        for blk in self.blocks:
            x = blk(x)

        x_norm = self.norm(x)
        return {
            "x_norm_clstoken": x_norm[:, 0],
            "x_norm_regtokens": x_norm[:, 1 : self.num_register_tokens + 1],
            "x_norm_patchtokens": x_norm[:, self.num_register_tokens + 1 :],
            "x_prenorm": x,
            "masks": masks,
        }

    def _get_intermediate_layers_not_chunked(self, x, n=1):
        x = self.prepare_tokens_with_masks(x)
        output, total_block_len = [], len(self.blocks)
        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def _get_intermediate_layers_chunked(self, x, n=1):
        x = self.prepare_tokens_with_masks(x)
        output, i, total_block_len = [], 0, len(self.blocks[-1])
        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )
        for block_chunk in self.blocks:
            for blk in block_chunk[i:]:
                x = blk(x)
                if i in blocks_to_take:
                    output.append(x)
                i += 1
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        norm=True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]]]:
        if self.chunked_blocks:
            outputs = self._get_intermediate_layers_chunked(x, n)
        else:
            outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs = [self.norm(out) for out in outputs]
        class_tokens = [out[:, 0] for out in outputs]
        outputs = [out[:, 1 + self.num_register_tokens:] for out in outputs]
        if reshape:
            B, _, w, h = x.shape
            outputs = [
                out.reshape(B, w // self.patch_size, h // self.patch_size, -1)
                   .permute(0, 3, 1, 2)
                   .contiguous()
                for out in outputs
            ]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)

    def forward(self, *args, is_training=False, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        return ret["x_prenorm"][:, self.num_register_tokens + 1 :]


# ── Model factory functions ────────────────────────────────────────────────

def vit_small(patch_size=16, num_register_tokens=4, **kwargs):
    return DinoV3VisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=RoPEMemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )


def vit_base(patch_size=16, num_register_tokens=4, **kwargs):
    return DinoV3VisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=RoPEMemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )


def vit_large(patch_size=16, num_register_tokens=4, **kwargs):
    return DinoV3VisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=RoPEMemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )


def vit_huge(patch_size=16, num_register_tokens=4, **kwargs):
    return DinoV3VisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=32,
        num_heads=20,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=RoPEMemEffAttention),
        num_register_tokens=num_register_tokens,
        ffn_layer="swiglufused",
        **kwargs,
    )


def DINOv3(model_name):
    """
    Create a DINOv3 ViT backbone.

    Args:
        model_name: one of {'small', 'base', 'large', 'huge'}

    Returns:
        DinoV3VisionTransformer with the correct architecture and
        patch_size=16, img_size=518, 4 register tokens.
    """
    model_zoo = {
        "small": vit_small,
        "base": vit_base,
        "large": vit_large,
        "huge": vit_huge,
    }

    return model_zoo[model_name](
        img_size=518,
        patch_size=16,
        init_values=1.0,
        ffn_layer="mlp" if model_name != "huge" else "swiglufused",
        block_chunks=0,
        num_register_tokens=4,
    )
