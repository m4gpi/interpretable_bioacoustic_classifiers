import itertools
import lightning as L
import numpy as np
import pandas as pd
import pathlib
import torch
import wandb

from typing import Any, Dict, List, Tuple

from src.core.utils import metrics

__all__ = ["SpeciesPredictions"]

class SpeciesPredictions(L.Callback):
    def __init__(
        self,
        save_dir: str,
        model_name: str,
        scope: str,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.scope = scope
        self.save_dir = pathlib.Path(save_dir).expanduser()
        self.save_dir.mkdir(exist_ok=True, parents=True)
        self.data = []

    def on_predict_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: pd.DataFrame,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        df = outputs
        df["dataloader_idx"] = dataloader_idx
        self.data.append(df)

    def on_predict_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> None:
        if len(self.data):
            data = pd.concat(self.data)
            data.to_parquet(self.save_dir / f"{self.scope}_{self.model_name}.parquet")
        self.data.clear()
