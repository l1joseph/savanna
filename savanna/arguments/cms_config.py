"""GlobalConfig mixin for the Continuum Memory System (CMS) MLP retrofit.

See savanna/model/operators/local/cms.py for the retrofit itself and
docs/superpowers/specs/2026-08-24-cms-wol3-retrofit-pilot-design.md (outer
evo2 repo) for the full design rationale. Mirrors the shape of
savanna/arguments/lora_config.py's GlobalConfigLoRA.
"""
from dataclasses import dataclass

try:
    from .template import GlobalConfigTemplate
except ImportError:
    from template import GlobalConfigTemplate


@dataclass
class GlobalConfigCMS(GlobalConfigTemplate):

    cms_retrofit: dict = None
    """
    Continuum Memory System (CMS) retrofit configuration dict (Nested
    Learning, Behrouz et al., arXiv:2512.24695, Section 7.1/7.3). Keys:
      'enabled': bool (default False) -- whether the CMS retrofit is active.
      'target_layers': "all" or list[int] -- which ParallelBlock
          layer_numbers get their mlp_type='llama' ParallelGLU wrapped in a
          ContinuumMemorySystem. Layers not in scope keep a plain ParallelGLU.
      'levels': list[dict], non-empty -- one entry per CMS level, each with:
          'chunk_size': int >= 1 -- Eq. 71's C^(l): number of TRUE optimizer
              steps (gradient-accumulation-boundary crossings, NOT
              micro-batches -- see savanna/training.py's cms_step_all) between
              this level's chunked SGD update.
          'lr': float >= 0 (default 0.0) -- Eq. 71's eta^(l). lr=0.0 means
              this level is NEVER updated (hard guarantee, no optimizer
              constructed at all -- see cms.py's CMSLevel.__init__).
          'name': str, optional (defaults to "level{i}").
    """

    def __post_init__(self):
        if self.cms_retrofit is not None and self.cms_retrofit.get("enabled", False):
            target_layers = self.cms_retrofit.get("target_layers", "all")
            if target_layers != "all" and not isinstance(target_layers, list):
                raise ValueError(
                    f"CMS 'target_layers' must be \"all\" or a list of ints, got {target_layers!r}"
                )

            levels = self.cms_retrofit.get("levels", [])
            if not isinstance(levels, list) or len(levels) < 1:
                raise ValueError("CMS 'levels' must be a non-empty list of level dicts")

            for lvl in levels:
                chunk_size = lvl.get("chunk_size")
                if not isinstance(chunk_size, int) or chunk_size < 1:
                    raise ValueError(
                        f"CMS level 'chunk_size' must be a positive integer, got {chunk_size!r}"
                    )
                lr = lvl.get("lr", 0.0)
                if not isinstance(lr, (int, float)) or lr < 0:
                    raise ValueError(f"CMS level 'lr' must be a non-negative number, got {lr!r}")
