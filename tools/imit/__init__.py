"""Phase 5B imitation learning toolkit for GigaLearn-CUDA.

Submodules:
  contracts   - frozen RLD1/IDG1/PSL1/.npz formats, constants and action table
  obs_replay  - Python port of the ``DefaultObs`` layout for replay states
  id_model    - inverse-dynamics network and feature builders
  train_id    - inverse-dynamics training CLI
  label_replays - pseudo-label generation CLI (PSL1)
  train_bc    - behavioral cloning training CLI and .npz export
  evaluate_bc - offline evaluation and report
"""

from __future__ import annotations

__version__ = "1.0.0"
