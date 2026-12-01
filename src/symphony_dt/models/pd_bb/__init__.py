"""pd_bb, an EXPERIMENTAL discrete observation model registered beside pd_v2.

It keeps the pd_v2 latent process and reads each endpoint as an integer sum score with a
beta-binomial likelihood. MoCA carries a transient practice term. `model.stan` is checked against
its sha256 when the model is fetched from the registry. pd_v2 is not touched.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["CARD", "HERE", "MODEL_SHA256"]

HERE = Path(__file__).resolve().parent

#: sha256 of model.stan. Change it only together with the file, in the same commit.
MODEL_SHA256 = "d828a462bfe07859b9d335b12b8676bce848bd87506078f7ab79fcf144c8a39c"

CARD = HERE / "card.md"
