"""pd_grm, an EXPERIMENTAL item-level measurement model registered beside pd_v2.

It keeps the pd_v2 latent process and reads MDS-UPDRS Part III item by item with a graded
response model. MoCA and SCOPA-AUT keep the pd_bb beta-binomial likelihood. `model.stan` is
checked against its sha256 when the model is fetched from the registry. pd_v2 is not touched.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["CARD", "HERE", "MODEL_SHA256"]

HERE = Path(__file__).resolve().parent

#: sha256 of model.stan. Change it only together with the file, in the same commit.
MODEL_SHA256 = "7fae8cff1d868f7300c96fae6de64cd810567b70dcc74c9def58b2fca39941d6"

CARD = HERE / "card.md"
