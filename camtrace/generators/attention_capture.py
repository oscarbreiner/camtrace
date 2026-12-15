"""Records the cross-attention of the selected heads while a generator runs."""
import torch

from ..method.readout import Attention

SPECIAL_TOKENS = 5  # the class and register tokens come before the patch tokens
TOP_K = 16


class AttentionCapture:
    """Use as a context manager around the generator, then read `attention()`.

    blocks: the transformer blocks of the stage-2 flow model. selected: the heads and steps to record.
    """

    def __init__(self, blocks, selected):
        self.blocks, self.selected = blocks, selected
        self.coords, self.maps, self.handles = None, {}, []

    def __enter__(self):
        heads_by_block = {}
        for head in self.selected.heads:
            block, head = divmod(head, self.blocks[0].cross_attn.num_heads)
            heads_by_block.setdefault(block, []).append(head)
        for block, heads in heads_by_block.items():
            module = self.blocks[block].cross_attn
            self.handles.append(module.register_forward_pre_hook(self._hook(block, heads), with_kwargs=True))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()

    def attention(self):
        return Attention(self.coords, self.maps, self.selected.patch_grid)

    def _hook(self, block, heads):
        step = 0

        @torch.no_grad()
        def hook(module, args, kwargs):
            nonlocal step
            x, context = args
            if not context.any():  # the unconditional pass of classifier-free guidance
                return
            step += 1
            if step not in self.selected.steps:
                return
            if self.coords is None:
                self.coords = x.coords[:, 1:].cpu().numpy()
            logits = self._logits(module, x.feats, context[0], kwargs.get("mask_weight"))
            for head in heads:
                prob, idx = logits[head].softmax(-1).topk(TOP_K)
                self.maps[step, block * module.num_heads + head] = idx.short().cpu().numpy(), prob.cpu().numpy()

        return hook

    def _logits(self, module, x, context, mask_weight):
        """The attention logits over the image patches. -> (heads, voxels, patches)"""
        q = module.to_q(x).float().unflatten(-1, (module.num_heads, -1))
        k = module.to_kv(context).float().chunk(2, dim=-1)[0].unflatten(-1, (module.num_heads, -1))
        if module.qk_rms_norm:
            q, k = module.q_rms_norm(q), module.k_rms_norm(k)
        k = k[SPECIAL_TOKENS:SPECIAL_TOKENS + self.selected.patch_grid**2]
        logits = torch.einsum("nhd,mhd->hnm", q, k) / q.shape[-1] ** 0.5
        if mask_weight is not None:  # Amodal3R weights each patch by its visible share
            logits = logits + torch.log(mask_weight[0, :, 0].float() + 1e-6)
        return logits
