"""Unit tests for the Continuum Memory System (CMS) MLP retrofit.

Mirrors tests/unit/test_lora.py's pattern: a Mock stand-in for the real
ParallelGLU interface, so these tests run CPU-only with no
torch.distributed.init_process_group call (real ParallelGLU requires
initialized Megatron-style process groups; MockParallelGLU reproduces its
forward math -- w3(act(w1(x)) * w2(x)) -- and its (output, bias) tuple
return, nothing else).

test_cms_identity_after_load_pretrained_matches_original_exactly is the
single most important test here: it is the real-Savanna-types version of
.claude/worktrees/agent-a98d644915f9142f7/cms_retrofit/tests/test_cms_identity.py's
core deliverable, now proving exact eta->0 identity through the actual
ContinuumMemorySystem class that ships inside Savanna, including its
(output, bias) tuple-return contract and its load_pretrained() checkpoint
path -- not a standalone reimplementation.
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from savanna.model.operators.local.cms import (
    CMSLevelConfig,
    ContinuumMemorySystem,
    frequencies_to_chunk_sizes,
)


class MockParallelGLU(nn.Module):
    """Mimics ParallelGLU's forward math and (output, bias) tuple return
    without any distributed/TE dependency -- see
    savanna/model/operators/local/base.py:171-220 (forward_func, forward)
    for the real implementation this reproduces. bias=False on every
    projection matches the real ParallelGLU's FlexLinear construction
    (base.py:130-166), so the returned bias is always None, exactly as in
    production."""

    def __init__(self, hidden_size: int = 32, ff_dim: int = 96):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, ff_dim, bias=False)
        self.w2 = nn.Linear(hidden_size, ff_dim, bias=False)
        self.w3 = nn.Linear(ff_dim, hidden_size, bias=False)

    def forward(self, hidden_states):
        out = self.w3(F.gelu(self.w1(hidden_states)) * self.w2(hidden_states))
        return out, None


EVO2_7B_HIDDEN = 4096
EVO2_7B_FF_DIM = 11008  # verified: rocm/configs/model/7b/evo2-7b-ft-ctx8k-wol3-smoke.yml:159 (outer repo)


def _pretrained_mlp(hidden_size: int, ff_dim: int, seed: int) -> MockParallelGLU:
    torch.manual_seed(seed)
    mlp = MockParallelGLU(hidden_size, ff_dim)
    with torch.no_grad():
        for p in mlp.parameters():
            p.mul_(0.02 / p.std())
    return mlp


def _make_cms(level_configs, hidden_size, ff_dim):
    return ContinuumMemorySystem(
        mlp_factory=lambda: MockParallelGLU(hidden_size, ff_dim),
        level_configs=level_configs,
    )


@pytest.mark.parametrize(
    "hidden_size,ff_dim",
    [
        (32, 96),                          # small toy shape, fast
        (EVO2_7B_HIDDEN, EVO2_7B_FF_DIM),  # real Evo2 7B MLP sublayer shape
    ],
)
def test_cms_identity_after_load_pretrained_matches_original_exactly(hidden_size, ff_dim):
    pretrained = _pretrained_mlp(hidden_size, ff_dim, seed=0)

    cms = _make_cms(
        [
            CMSLevelConfig(chunk_size=1, lr=0.0, name="fast"),
            CMSLevelConfig(chunk_size=25, lr=0.0, name="medium"),
            CMSLevelConfig(chunk_size=250, lr=0.0, name="slow"),
        ],
        hidden_size,
        ff_dim,
    )
    cms.load_pretrained(pretrained.state_dict())

    torch.manual_seed(123)
    x = torch.randn(4, 9, hidden_size)  # [batch, seq_len, hidden] -- Evo2's [B, L, H] convention

    with torch.no_grad():
        expected_out, expected_bias = pretrained(x)
        actual_out, actual_bias = cms(x)

    assert torch.equal(expected_out, actual_out), (
        "CMS with all levels frozen (lr=0) must be bit-for-bit identical to the original "
        "pretrained MLP's forward pass after load_pretrained(). This is the core "
        "correctness contract of the retrofit."
    )
    assert expected_bias is None and actual_bias is None, (
        "bias must be None on both sides (bias=False everywhere) -- confirms the "
        "(output, bias) tuple contract ParallelBlock.sequential_residual_forward "
        "relies on (block.py:1170: mlp_output, mlp_bias = self.mlp(output))"
    )


def test_cms_identity_survives_training_steps_when_frozen():
    """Frozen levels must stay frozen -- and forward() must stay identical to
    the original pretrained MLP -- even after many simulated training steps
    (forward, backward, and step() calls), including steps landing on every
    level's chunk boundary."""
    hidden_size, ff_dim = 32, 96
    pretrained = _pretrained_mlp(hidden_size, ff_dim, seed=1)

    cms = _make_cms(
        [
            CMSLevelConfig(chunk_size=1, lr=0.0, name="fast"),
            CMSLevelConfig(chunk_size=3, lr=0.0, name="medium"),
            CMSLevelConfig(chunk_size=7, lr=0.0, name="slow"),
        ],
        hidden_size,
        ff_dim,
    )
    cms.load_pretrained(pretrained.state_dict())

    torch.manual_seed(7)
    x = torch.randn(2, 5, hidden_size)

    for _ in range(50):  # well past every level's chunk boundary many times over
        out, _bias = cms(x)
        loss = out.pow(2).sum()
        loss.backward()
        cms.step()

    with torch.no_grad():
        expected_out, _ = pretrained(x)
        actual_out, _ = cms(x)
    assert torch.equal(expected_out, actual_out)

    for level in cms.levels:
        assert level.weights_equal(cms.mlp_base_frozen), (
            f"level {level.name!r} (lr=0) drifted from its frozen init after training steps"
        )


def test_nonzero_lr_level_actually_diverges_from_frozen_base():
    """Guards against a vacuous identity test: a level with lr>0, once it
    crosses its chunk boundary with a nonzero gradient, DOES change its
    weights and DOES change the CMS output."""
    hidden_size, ff_dim = 32, 96
    cms = _make_cms([CMSLevelConfig(chunk_size=1, lr=0.1, name="fast")], hidden_size, ff_dim)

    torch.manual_seed(99)
    x = torch.randn(2, 5, hidden_size)

    with torch.no_grad():
        out_before, _ = cms(x)
        out_before = out_before.clone()
    weights_before = copy.deepcopy(cms.levels[0].mlp.state_dict())

    out, _bias = cms(x)
    loss = out.pow(2).sum()
    loss.backward()
    update_happened = cms.step()["fast"]
    assert update_happened, "chunk_size=1 level should update on every call"

    weights_after = cms.levels[0].mlp.state_dict()
    assert any(
        not torch.equal(weights_before[k], weights_after[k]) for k in weights_before
    ), "level with lr>0 should have different weights after crossing a chunk boundary"

    with torch.no_grad():
        out_after, _ = cms(x)
    assert not torch.equal(out_before, out_after)


def test_chunked_schedule_only_updates_on_chunk_boundaries():
    """Directly verifies Eq. 71's 'if i == 0 (mod C), else no update'
    schedule: a level with chunk_size=4 must have UNCHANGED weights after
    steps 1, 2, 3, and CHANGED weights after step 4."""
    hidden_size, ff_dim = 16, 48
    cms = _make_cms([CMSLevelConfig(chunk_size=4, lr=0.05, name="lvl")], hidden_size, ff_dim)
    level = cms.levels[0]

    torch.manual_seed(5)
    x = torch.randn(2, 3, hidden_size)

    for step in range(1, 8):
        weights_before = copy.deepcopy(level.mlp.state_dict())
        out, _bias = cms(x)
        loss = out.pow(2).sum()
        loss.backward()
        updated = cms.step()["lvl"]
        weights_after = level.mlp.state_dict()
        changed = any(not torch.equal(weights_before[k], weights_after[k]) for k in weights_before)

        if step % 4 == 0:
            assert updated and changed, f"step {step} should be a chunk boundary (update expected)"
        else:
            assert not updated and not changed, f"step {step} should NOT update (not a chunk boundary)"


def test_frequencies_to_chunk_sizes():
    assert frequencies_to_chunk_sizes([1, 2, 4], base_chunk_size=16) == [16, 8, 4]
    assert frequencies_to_chunk_sizes([1, 3], base_chunk_size=10) == [10, 3]  # round(10/3)=3
    with pytest.raises(ValueError):
        frequencies_to_chunk_sizes([0], base_chunk_size=8)


def test_cms_rejects_empty_level_list():
    with pytest.raises(ValueError):
        _make_cms([], 8, 24)


def test_is_cms_param_tagged_on_all_parameters():
    """Every parameter of mlp_base_frozen and every level must carry
    _is_cms_param=True -- Task 2's get_params_for_weight_decay_optimization
    exclusion depends on this tag existing on ALL CMS-owned params, not just
    the trainable ones."""
    cms = _make_cms(
        [CMSLevelConfig(chunk_size=1, lr=0.0), CMSLevelConfig(chunk_size=5, lr=0.01)],
        16,
        32,
    )
    for p in cms.mlp_base_frozen.parameters():
        assert getattr(p, "_is_cms_param", False) is True
    for level in cms.levels:
        for p in level.mlp.parameters():
            assert getattr(p, "_is_cms_param", False) is True


def test_sync_grads_across_data_parallel_group_noop_without_distributed():
    """Documents and tests the "unit tests run without a process group"
    contract from CMSLevel.sync_grads_across_data_parallel_group's docstring
    -- must not raise when torch.distributed isn't initialized."""
    assert not torch.distributed.is_initialized()
    cms = _make_cms([CMSLevelConfig(chunk_size=1, lr=0.1)], 8, 16)
    x = torch.randn(2, 3, 8)
    out, _bias = cms(x)
    out.pow(2).sum().backward()
    cms.levels[0].sync_grads_across_data_parallel_group()  # must not raise
    cms.levels[0].maybe_update()  # must not raise either (calls sync internally)


def test_cms_forward_returns_tuple_matching_parallel_glu_interface():
    cms = _make_cms([CMSLevelConfig(chunk_size=1, lr=0.0)], 8, 16)
    x = torch.randn(2, 3, 8)
    result = cms(x)
    assert isinstance(result, tuple) and len(result) == 2
    out, bias = result
    assert isinstance(out, torch.Tensor)
    assert bias is None


def test_get_params_for_weight_decay_optimization_excludes_cms_params():
    """Task 2's contract: get_params_for_weight_decay_optimization must
    exclude every CMS-owned parameter from every returned param group, so
    DeepSpeed's own optimizer never touches them."""
    from types import SimpleNamespace

    from savanna.model.utils import get_params_for_weight_decay_optimization

    class TinyModelWithCMS(nn.Module):
        def __init__(self):
            super().__init__()
            self.plain_linear = nn.Linear(8, 8)
            self.cms_mlp = _make_cms([CMSLevelConfig(chunk_size=1, lr=0.01)], 8, 16)

    model = TinyModelWithCMS()
    global_config = SimpleNamespace(
        wd_free_lr=None,
        optimizer={"params": {"lr": 1e-4}},
        weight_decay=0.1,
        hyena_filter_wd=0.0,
        lr_medium_hyena=None,
        lora=None,
    )

    param_groups = get_params_for_weight_decay_optimization(model, global_config)
    all_returned_params = {id(p) for group in param_groups for p in group["params"]}

    cms_param_ids = {id(p) for p in model.cms_mlp.parameters()}
    assert not (all_returned_params & cms_param_ids), (
        "no CMS-owned parameter may appear in any DeepSpeed optimizer param group"
    )

    plain_param_ids = {id(p) for p in model.plain_linear.parameters()}
    assert plain_param_ids <= all_returned_params, (
        "non-CMS parameters must be unaffected by the exclusion filter"
    )


def test_cms_step_all_calls_step_only_on_cms_modules():
    """Task 3's training-loop hook contract: cms_step_all must call .step()
    on every ContinuumMemorySystem in the model and touch nothing else."""
    from unittest.mock import MagicMock

    from savanna.training import cms_step_all

    cms_a = _make_cms([CMSLevelConfig(chunk_size=1, lr=0.01)], 8, 16)
    cms_b = _make_cms([CMSLevelConfig(chunk_size=5, lr=0.02)], 8, 16)
    cms_a.step = MagicMock(wraps=cms_a.step)
    cms_b.step = MagicMock(wraps=cms_b.step)

    outer = nn.Module()
    outer.block0 = nn.Module()
    outer.block0.mlp = cms_a
    outer.block1 = nn.Module()
    outer.block1.mlp = nn.Linear(8, 8)  # plain, non-CMS -- must be left alone
    outer.block2 = nn.Module()
    outer.block2.mlp = cms_b

    fake_engine = MagicMock()
    fake_engine.module = outer

    cms_step_all(fake_engine)

    cms_a.step.assert_called_once()
    cms_b.step.assert_called_once()


def test_make_cms_custom_load_fn_duplicates_flat_weights_into_all_levels():
    """Task 4's contract: a flat (non-CMS) source state dict -- exactly what
    a real base-model checkpoint looks like -- must land IDENTICALLY in
    mlp_base_frozen and every level after going through
    _make_cms_custom_load_fn's custom_load_fn."""
    from savanna.checkpointing import _make_cms_custom_load_fn

    hidden_size, ff_dim = 16, 32

    class TinyModelWithCMS(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _make_cms(
                [CMSLevelConfig(chunk_size=1, lr=0.0), CMSLevelConfig(chunk_size=5, lr=0.01)],
                hidden_size,
                ff_dim,
            )

    dst = TinyModelWithCMS()

    pretrained = _pretrained_mlp(hidden_size, ff_dim, seed=42)
    src = {f"mlp.{k}": v for k, v in pretrained.state_dict().items()}  # flat, non-CMS checkpoint shape

    custom_load_fn = _make_cms_custom_load_fn(dst, strict=True)
    custom_load_fn(src, dst)

    for name, expected in pretrained.state_dict().items():
        assert torch.equal(dst.mlp.mlp_base_frozen.state_dict()[name], expected)
        for level in dst.mlp.levels:
            assert torch.equal(level.mlp.state_dict()[name], expected)


def test_make_cms_custom_load_fn_passes_through_already_cms_shaped_source():
    """Reloading an already-CMS-trained checkpoint (e.g. for scoring or
    resuming) must NOT re-trigger the flat-weights retrofit path -- its
    mlp_base_frozen.*/levels.*.mlp.* keys should land in the matching
    destination submodules unchanged, not be misinterpreted as flat keys
    and duplicated across every level again."""
    from savanna.checkpointing import _make_cms_custom_load_fn

    hidden_size, ff_dim = 16, 32

    class TinyModelWithCMS(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _make_cms(
                [CMSLevelConfig(chunk_size=1, lr=0.0), CMSLevelConfig(chunk_size=5, lr=0.01)],
                hidden_size,
                ff_dim,
            )

    src_model = TinyModelWithCMS()
    # Diverge each copy's weights so a pass-through can be distinguished from
    # an (incorrect) re-duplication of e.g. the base copy into every level.
    with torch.no_grad():
        for p in src_model.mlp.mlp_base_frozen.parameters():
            p.add_(1.0)
        for i, level in enumerate(src_model.mlp.levels):
            for p in level.mlp.parameters():
                p.add_(10.0 * (i + 1))

    # src_model.state_dict() already includes the "mlp." prefix from
    # TinyModelWithCMS's own `self.mlp = ...` attribute -- unlike
    # test_make_cms_custom_load_fn_duplicates_flat_weights_into_all_levels
    # above, which builds its source dict from a bare MLP module (no
    # wrapper), do NOT re-prefix here.
    src = src_model.state_dict()

    dst = TinyModelWithCMS()
    custom_load_fn = _make_cms_custom_load_fn(dst, strict=True)
    custom_load_fn(src, dst)

    for name, expected in src_model.mlp.mlp_base_frozen.state_dict().items():
        assert torch.equal(dst.mlp.mlp_base_frozen.state_dict()[name], expected)
    for i, (src_level, dst_level) in enumerate(zip(src_model.mlp.levels, dst.mlp.levels)):
        for name, expected in src_level.mlp.state_dict().items():
            assert torch.equal(dst_level.mlp.state_dict()[name], expected), (
                f"level {i} key {name} did not pass through unchanged -- "
                f"likely mis-remapped as a flat retrofit key"
            )


def test_make_cms_custom_load_fn_falls_back_to_plain_load_without_cms_modules():
    """When the destination model has no CMS-wrapped modules at all (plain
    FT), custom_load_fn must behave exactly like a normal load_state_dict --
    Task 4 must not change behavior for non-CMS models."""
    from savanna.checkpointing import _make_cms_custom_load_fn

    class PlainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MockParallelGLU(8, 16)

    dst = PlainModel()
    pretrained = _pretrained_mlp(8, 16, seed=1)
    src = {f"mlp.{k}": v for k, v in pretrained.state_dict().items()}

    custom_load_fn = _make_cms_custom_load_fn(dst, strict=True)
    custom_load_fn(src, dst)

    for name, expected in pretrained.state_dict().items():
        assert torch.equal(dst.mlp.state_dict()[name], expected)
