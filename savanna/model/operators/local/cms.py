"""Continuum Memory System (CMS) retrofit for Savanna's ParallelGLU MLP sublayer.

Implements the chunked, multi-timescale weight-update schedule from:

    Behrouz, Razaviyayn, Zhong, Mirrokni. "Nested Learning: The Illusion of Deep
    Learning Architecture." Google Research, arXiv:2512.24695, NeurIPS 2025.
    Section 7.1 (Continuum Memory System, Eq. 70-71), Section 7.3 (Ad-hoc Level
    Stacking / retrofitting pretrained MLP blocks into a CMS).

This is the real-Savanna-types version of the standalone prototype at
.claude/worktrees/agent-a98d644915f9142f7/cms_retrofit/cms.py (uncommitted
worktree). See docs/superpowers/specs/2026-08-24-cms-wol3-retrofit-pilot-design.md
(outer evo2 repo) for the four deliberate deviations from that prototype and
why each was necessary for a real integration. Short version: this wraps the
LIVE ParallelGLU class (not a standalone reimplementation), forward() returns
the (output, bias) tuple ParallelBlock expects, the constructor seeds levels
from its own freshly-initialized base rather than a pretrained_state_dict
argument (none exists yet at model-construction time), and pretrained weights
are installed later via load_pretrained() from savanna/checkpointing.py's
_make_cms_custom_load_fn.

WHY ADDITIVE ENSEMBLE, NOT LITERAL EQ. 70 COMPOSITION
--------------------------------------------------------
Eq. 70 defines CMS as literal nested composition over k DISTINCT pretrained
blocks. Retrofitting ONE already-pretrained MLP sublayer means every level
has to be seeded from copies of the SAME block, and composing k copies of the
same nonlinear function is not idempotent: MLP(MLP(x)) != MLP(x) for k > 1.
That conflicts with this retrofit's load-bearing requirement -- eta_l -> 0 for
every level must exactly recover the original pretrained MLP's output
(verified by unit test, see tests/unit/test_cms.py). This module instead
implements CMS levels as an additive multi-timescale residual ensemble around
a permanently-frozen base copy:

    forward(x) = mlp_base_frozen(x) + sum_l [ level_l(x) - mlp_base_frozen(x) ]

Because level_l's parameters are only ever touched by its own chunked SGD
update (Eq. 71), and that update is skipped entirely whenever eta_l == 0
(no optimizer is even constructed -- see CMSLevel.__init__), a level with
eta_l == 0 stays bit-for-bit identical to mlp_base_frozen forever, so its
delta term is exactly zero by construction. When every level is frozen this
way, forward(x) == mlp_base_frozen(x) exactly.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from savanna import mpu
from savanna.model.operators.local.base import ParallelGLU


@dataclass
class CMSLevelConfig:
    """One level of the CMS stack.

    chunk_size: C^(l) in Eq. 71 -- number of TRUE optimizer steps (see
        savanna/training.py's cms_step_all, called only on
        model.is_gradient_accumulation_boundary(), never per micro-batch)
        between this level's chunked weight update.
    lr: eta^(l) in Eq. 71. lr=0.0 is a hard guarantee this level's weights
        are NEVER modified (see CMSLevel.__init__ -- no optimizer is even
        constructed for lr=0).
    name: optional label, defaults to "level{i}".
    """

    chunk_size: int
    lr: float = 0.0
    name: Optional[str] = None


def frequencies_to_chunk_sizes(frequencies: List[float], base_chunk_size: int) -> List[int]:
    """C^(l) = max_i(C^(i)) / f_l (Eq. 70), with `base_chunk_size` standing in
    for max_i(C^(i)). Higher frequency -> smaller chunk size (updates more
    often). Rounds to the nearest integer >= 1."""
    if base_chunk_size < 1:
        raise ValueError("base_chunk_size must be >= 1")
    out = []
    for f in frequencies:
        if f <= 0:
            raise ValueError(f"frequency must be > 0, got {f}")
        out.append(max(1, round(base_chunk_size / f)))
    return out


def _tag_cms_params(module: nn.Module) -> None:
    """Mark every parameter of `module` as CMS-owned, mirroring savanna/lora.py's
    `_is_lora_param` convention. Consumed by
    savanna/model/utils.py::get_params_for_weight_decay_optimization to
    exclude these params from DeepSpeed's optimizer entirely (unlike LoRA
    params, which get their own group but are still stepped by DeepSpeed --
    CMS levels are stepped only by their own external chunked SGD, see
    CMSLevel.maybe_update)."""
    for p in module.parameters():
        p._is_cms_param = True


class CMSLevel(nn.Module):
    """A single frequency level: a copy of the base MLP plus the chunked SGD
    update rule of Eq. 71.

        theta_{i+1} = theta_i - sum_{t=i-C}^{i} eta_t * grad f(theta_t; x_t)   if i == 0 (mod C)
                    = theta_i                                                  otherwise

    Gradient accumulation across the chunk is implemented by simply NOT
    calling zero_grad() between forward/backward calls until a chunk boundary
    is reached -- PyTorch autograd sums gradients into .grad across repeated
    backward() calls by default, which is exactly the sum_{t=i-C}^{i} in
    Eq. 71. eta_t is treated as constant within a level (eta^(l)), a
    documented simplification of the paper's per-step eta_t.
    """

    def __init__(self, mlp: ParallelGLU, chunk_size: int, lr: float, name: str = ""):
        super().__init__()
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if lr < 0:
            raise ValueError("lr must be >= 0")
        self.mlp = mlp
        self.chunk_size = chunk_size
        self.lr = lr
        self.name = name
        self._step_count = 0
        # Plain SGD, momentum=0: Eq. 71 is exactly a (delayed, chunk-summed)
        # gradient descent step, with no momentum term. lr=0 levels get no
        # optimizer at all -- this is the hard guarantee behind the eta->0
        # identity test, not just a "lr happens to be zero" runtime behavior.
        self._optimizer = (
            torch.optim.SGD(self.mlp.parameters(), lr=lr, momentum=0.0) if lr > 0.0 else None
        )

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.mlp(hidden_states)

    def sync_grads_across_data_parallel_group(self) -> None:
        """Manually all-reduce (mean) this level's gradients across the
        data-parallel group before its chunked optimizer step.

        Required because this level's SGD optimizer lives OUTSIDE DeepSpeed's
        engine (see get_params_for_weight_decay_optimization's _is_cms_param
        exclusion) -- DeepSpeed only reduces gradients for parameters
        registered in ITS OWN optimizer's param groups. Without this, each
        data-parallel rank's copy of a level would silently diverge after its
        first chunked update (e.g. global_num_gpus=4, model_parallel_size=1
        in the ctx8k-wol3-smoke recipe -> data-parallel world size 4).

        No-op if torch.distributed isn't initialized (unit tests run without
        a process group -- see tests/unit/test_cms.py) or if the
        data-parallel group has world size 1.
        """
        if not torch.distributed.is_initialized():
            return
        dp_group = mpu.get_data_parallel_group()
        dp_world_size = torch.distributed.get_world_size(group=dp_group)
        if dp_world_size <= 1:
            return
        for p in self.mlp.parameters():
            if p.grad is not None:
                torch.distributed.all_reduce(p.grad, group=dp_group)
                p.grad.div_(dp_world_size)

    def maybe_update(self) -> bool:
        """Call once per TRUE training step (see savanna/training.py's
        cms_step_all), after loss.backward() has accumulated gradients into
        this level's parameters. Applies Eq. 71's chunked update. Returns
        True iff an update was actually applied this call.

        Frozen levels (lr == 0, self._optimizer is None) return False
        unconditionally and never touch self.mlp's parameters -- this is
        what tests/unit/test_cms.py relies on for the eta->0 identity
        guarantee."""
        self._step_count += 1
        if self._optimizer is None:
            return False
        if self._step_count % self.chunk_size == 0:
            self.sync_grads_across_data_parallel_group()
            self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
            return True
        return False

    def reset(self) -> None:
        self._step_count = 0
        if self._optimizer is not None:
            self._optimizer.zero_grad(set_to_none=True)

    def weights_equal(self, other: nn.Module) -> bool:
        """Exact (bit-for-bit) parameter comparison against another module
        with the same architecture. Used by tests to confirm frozen levels
        never drift."""
        sd_a, sd_b = self.mlp.state_dict(), other.state_dict()
        if sd_a.keys() != sd_b.keys():
            return False
        return all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)


class ContinuumMemorySystem(nn.Module):
    """Retrofits a single ParallelGLU MLP sublayer into a k-level CMS stack.

    forward(x) = mlp_base_frozen(x) + sum_l [ level_l(x) - mlp_base_frozen(x) ]

    Returns (output, bias) matching ParallelGLU.forward's contract -- bias is
    always None since every ParallelGLU in this pipeline uses bias=False, but
    the tuple shape itself is load-bearing for
    ParallelBlock.sequential_residual_forward's
    `mlp_output, mlp_bias = self.mlp(output)` call (savanna/model/block.py).

    Unlike the standalone prototype, the constructor does NOT take a
    pretrained_state_dict -- ParallelBlock.__init__ runs before
    load_checkpoint(), so no pretrained weights exist yet at construction
    time. Instead every level is seeded from the freshly-initialized base's
    own state (all k+1 copies start bit-identical to EACH OTHER, not yet to
    any "pretrained" values). Call load_pretrained() later, from checkpoint
    load time, to install real pretrained weights into every copy -- see
    savanna/checkpointing.py's _make_cms_custom_load_fn.
    """

    def __init__(
        self,
        mlp_factory: Callable[[], ParallelGLU],
        level_configs: List[CMSLevelConfig],
    ):
        super().__init__()
        if len(level_configs) < 1:
            raise ValueError("CMS needs at least one level")

        base = mlp_factory()
        for p in base.parameters():
            p.requires_grad_(False)
        _tag_cms_params(base)
        self.mlp_base_frozen = base
        base_state = copy.deepcopy(base.state_dict())

        levels = []
        for i, cfg in enumerate(level_configs):
            level_mlp = mlp_factory()
            level_mlp.load_state_dict(copy.deepcopy(base_state))
            _tag_cms_params(level_mlp)
            levels.append(
                CMSLevel(
                    level_mlp,
                    chunk_size=cfg.chunk_size,
                    lr=cfg.lr,
                    name=cfg.name or f"level{i}",
                )
            )
        self.levels = nn.ModuleList(levels)

    def load_pretrained(self, pretrained_state_dict: dict) -> None:
        """Load a single (non-CMS) ParallelGLU's pretrained state dict into
        the frozen base copy AND every level, so all k+1 copies start
        bit-identical to the original pretrained MLP (Section 7.3's ad-hoc
        level stacking). Used both by savanna/checkpointing.py's
        _make_cms_custom_load_fn (real checkpoint loading) and by
        tests/unit/test_cms.py (constructing a known-identity CMS instance
        without a full checkpoint)."""
        self.mlp_base_frozen.load_state_dict(pretrained_state_dict, strict=True)
        for level in self.levels:
            level.mlp.load_state_dict(copy.deepcopy(pretrained_state_dict), strict=True)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        base_out, base_bias = self.mlp_base_frozen(hidden_states)
        out = base_out
        for level in self.levels:
            level_out, _level_bias = level(hidden_states)
            out = out + (level_out - base_out)
        return out, base_bias

    def step(self) -> Dict[str, bool]:
        """Call once per TRUE training step (savanna/training.py's
        cms_step_all), after loss.backward(). Applies each level's chunked
        update independently. Returns {level_name: did_it_update_this_call}."""
        return {level.name: level.maybe_update() for level in self.levels}

    def reset(self) -> None:
        for level in self.levels:
            level.reset()

    def all_frozen(self) -> bool:
        return all(level.lr == 0.0 for level in self.levels)

    def level_param_count(self) -> int:
        """Total parameter count actually ADDED by the retrofit (all k
        levels; mlp_base_frozen is not counted since it is architecturally
        identical to, and could in principle just BE, the original
        unretrofitted MLP)."""
        return sum(p.numel() for level in self.levels for p in level.mlp.parameters())
