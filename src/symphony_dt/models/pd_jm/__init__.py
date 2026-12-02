"""pd_jm, an EXPERIMENTAL joint model of scores, dropout and death registered beside pd_v2.

It keeps the pd_v2 latent process and observation model and adds competing hazards of dropout
and death that depend on the latent state. `model.stan` is checked against its sha256 when the
model is fetched from the registry. pd_v2 is not touched.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["CARD", "HERE", "MODEL_SHA256"]

HERE = Path(__file__).resolve().parent

#: sha256 of model.stan. Change it only together with the file, in the same commit.
MODEL_SHA256 = "33f5903198496d52ba4a7ac1edfa5ebc7cb76c4c23997fb1068982196cfdcbb6"

CARD = HERE / "card.md"
