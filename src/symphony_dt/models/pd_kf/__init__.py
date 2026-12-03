"""pd_kf, an EXPERIMENTAL model registered beside pd_v2 with the process innovations integrated out.

It keeps the pd_v2 latent process, priors, observation model and data block. The innovations are
integrated out per participant by an extended Kalman filter, so the sampler no longer carries three
parameters per grid step. `model.stan` is checked against its sha256 when the model is fetched from
the registry. pd_v2 is not touched.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["CARD", "HERE", "MODEL_SHA256"]

HERE = Path(__file__).resolve().parent

#: sha256 of model.stan. Change it only together with the file, in the same commit.
MODEL_SHA256 = "b55eedbcfce263398054725914751be63f0e477d46b71769a6d7ada94eaff9a1"

CARD = HERE / "card.md"
