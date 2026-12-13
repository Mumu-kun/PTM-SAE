"""Hugging Face-style configuration classes for baseline monolithic Sparse Autoencoders."""

from transformers import PretrainedConfig


class SAEConfig(PretrainedConfig):
    """Base configuration shared by all monolithic baseline SAE variants."""

    model_type = "ptm-sae"

    def __init__(self, d_in: int = 1280, d_hidden: int = 4096, **kwargs):
        self.d_in = d_in
        self.d_hidden = d_hidden
        super().__init__(**kwargs)


class TopKSAEConfig(SAEConfig):
    """Configuration for the exact k-sparse TopK SAE (Gao et al., 2024)."""

    model_type = "ptm-sae-topk"

    def __init__(
        self,
        d_in: int = 1280,
        d_hidden: int = 4096,
        k: int = 32,
        auxk_coefficient: float = 0.0,
        k_aux: int | None = None,
        activation_scale: float = 1.0,
        **kwargs,
    ):
        self.k = k
        # Rescales inputs internally so TopK, JumpReLU and Gated all live in the same E[||x||^2]=1 space
        # whatever the raw activation magnitude (and a learning rate means the same across them). 1.0 is a
        # no-op, which is also what checkpoints saved before this field existed load as.
        self.activation_scale = activation_scale
        # AuxK (dead-latent auxiliary reconstruction loss) is off by default, matching the
        # "track and report only" baseline decision — set auxk_coefficient > 0 to enable it as
        # an ablation parameter. k_aux defaults to a power of two near d_in/2 if left unset
        # (Gao et al., 2024's own heuristic: 512 for GPT-2 small's d_model=768).
        self.auxk_coefficient = auxk_coefficient
        self.k_aux = k_aux
        super().__init__(d_in=d_in, d_hidden=d_hidden, **kwargs)


class JumpReLUSAEConfig(SAEConfig):
    """Configuration for the step-threshold JumpReLU SAE (Rajamanoharan et al., 2024)."""

    model_type = "ptm-sae-jumprelu"

    def __init__(
        self,
        d_in: int = 1280,
        d_hidden: int = 4096,
        bandwidth: float = 2.0,
        init_threshold: float = 0.001,
        activation_scale: float = 1.0,
        **kwargs,
    ):
        self.bandwidth = bandwidth
        self.init_threshold = init_threshold
        # Rescales inputs internally so bandwidth/init_threshold operate at the scale the
        # literature calibrates them for (E[||x||^2]=1), regardless of the raw activation
        # magnitude this SAE is actually fed. 1.0 is a no-op — see modeling_sae.py's forward().
        self.activation_scale = activation_scale
        super().__init__(d_in=d_in, d_hidden=d_hidden, **kwargs)


class BatchTopKSAEConfig(TopKSAEConfig):
    """Configuration for BatchTopK: a per-batch (not per-residue) sparsity budget, letting
    complex residues borrow more latents than simple ones (Bussmann, 2024)."""

    model_type = "ptm-sae-batchtopk"

    def __init__(
        self,
        d_in: int = 1280,
        d_hidden: int = 4096,
        k: int = 32,
        # AuxK is on by default here, matching BatchTopK's own published recipe (unlike plain
        # TopK, where it's an opt-in ablation).
        auxk_coefficient: float = 1.0 / 32.0,
        k_aux: int | None = None,
        threshold_ema_decay: float = 0.99,
        **kwargs,
    ):
        self.threshold_ema_decay = threshold_ema_decay
        super().__init__(
            d_in=d_in, d_hidden=d_hidden, k=k, auxk_coefficient=auxk_coefficient, k_aux=k_aux, **kwargs
        )


class StratifiedTopKSAEConfig(TopKSAEConfig):
    """Configuration for the stratified TopK SAE: one TopK dictionary per residue head, a token routed to its own
    head by its amino acid (hard routing, no learned router).

    `head_widths` sets each head's number of latents, `d_hidden` is their sum. `residue_head` maps a residue code
    (0..20, the vocabulary of `ptm_sae.training.residue_dominance`) to a head index; `head_names` only labels the
    heads for reports. `k` is the number of active latents per token inside its head, so L0 equals k by construction.
    """

    model_type = "ptm-sae-stratified-topk"

    def __init__(
        self,
        d_in: int = 1280,
        head_widths: list[int] | tuple[int, ...] = (4096,),
        residue_head: list[int] | None = None,
        head_names: list[str] | None = None,
        d_hidden: int | None = None,  # derived; accepted only because a saved config carries it
        k: int = 32,
        **kwargs,
    ):
        self.head_widths = [int(width) for width in head_widths]
        self.residue_head = list(residue_head) if residue_head is not None else [0] * 21
        self.head_names = list(head_names) if head_names is not None else [f"head{i}" for i in range(len(self.head_widths))]
        super().__init__(d_in=d_in, d_hidden=sum(self.head_widths), k=k, **kwargs)


class BlockTopKSAEConfig(TopKSAEConfig):
    """Configuration for the block TopK SAE: the dictionary is cut into contiguous blocks of latents, and each token may
    only use the blocks visible to it; its `k` active latents are one TopK over everything it can see.

    `block_mode` says which blocks a token sees:
      shared_plus_head   block 0 is shared by every token; blocks 1.. are residue heads. A token sees the shared block and
                         the head `residue_head` assigns to its amino acid (a head index, so block = head + 1).
      own_plus_router    one block per residue head (`residue_head` indexes the blocks). A token sees its own block plus the
                         `router_chosen` best-scoring other blocks of a learned linear router on the activation.
      router_only        no residue knowledge: a token sees the `router_chosen` best-scoring blocks of the router.
    `block_widths` sets each block's number of latents, `d_hidden` is their sum; `head_names` only labels residue heads.
    """

    model_type = "ptm-sae-block-topk"
    BLOCK_MODES = ("shared_plus_head", "own_plus_router", "router_only")

    def __init__(
        self,
        d_in: int = 1280,
        block_widths: list[int] | tuple[int, ...] = (4096,),
        block_mode: str = "router_only",
        router_chosen: int = 1,
        residue_head: list[int] | None = None,
        head_names: list[str] | None = None,
        d_hidden: int | None = None,  # derived; accepted only because a saved config carries it
        k: int = 32,
        **kwargs,
    ):
        self.block_widths = [int(width) for width in block_widths]
        self.block_mode = block_mode
        self.router_chosen = int(router_chosen)
        self.residue_head = list(residue_head) if residue_head is not None else [0] * 21
        self.head_names = list(head_names) if head_names is not None else None
        super().__init__(d_in=d_in, d_hidden=sum(self.block_widths), k=k, **kwargs)


class GatedSAEConfig(SAEConfig):
    """Configuration for Gated SAE: a hard gate (which latents fire) trained separately from
    a magnitude path (how strong), avoiding L1 shrinkage without needing a straight-through
    estimator (Rajamanoharan et al., 2024a).

    No architecture-specific fields beyond d_in/d_hidden: the model returns raw `mse_loss`,
    `l1_loss`, and `aux_loss` components (mirroring how JumpReLUSAEConfig carries no
    l0_coefficient either) — the L1 penalty weight is a training-loop concern, set in
    SAETrainingConfig, not baked into the model.
    """

    model_type = "ptm-sae-gated"

    def __init__(self, d_in: int = 1280, d_hidden: int = 4096, activation_scale: float = 1.0, **kwargs):
        # Same role as JumpReLUSAEConfig.activation_scale — keeps the gate's L1 penalty and
        # magnitude path operating at a consistent, literature-comparable input scale. 1.0 is a
        # no-op, so this is inert unless explicitly set.
        self.activation_scale = activation_scale
        super().__init__(d_in=d_in, d_hidden=d_hidden, **kwargs)
