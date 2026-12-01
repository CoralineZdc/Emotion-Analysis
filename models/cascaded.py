"""Cascaded Age Estimation module based on Antipov et al. (2016)."""

from pathlib import Path
from typing import Optional, Tuple
import torch

from src.utils import get_project_root, get_simu_params, load_model


class CascadedAgeEstimator(torch.nn.Module):
    """
    Cascaded Age Estimation module based on Antipov et al. (2016).
    Infers age with the general model first. If predicted general age < 18,
    replaces it with the age inferred by the child-specialized model.
    """
    def __init__(
        self,
        general_model: torch.nn.Module,
        child_model: torch.nn.Module,
        child_threshold: float = 18.0,
    ):
        super().__init__()
        self.general_model = general_model
        self.child_model = child_model
        self.child_threshold = child_threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gen_preds = self.general_model(x)
        child_preds = self.child_model(x)

        if gen_preds.dim() == 1:
            gen_preds = gen_preds.unsqueeze(-1)
        if child_preds.dim() == 1:
            child_preds = child_preds.unsqueeze(-1)

        return torch.where(gen_preds < self.child_threshold, child_preds, gen_preds)



def load_single_model(state_dict_path: Path, simu_params: dict, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    """Helper function to load a model given its state dict path using test.py pipeline logic."""
    model_name = simu_params.get("model", "resnet18")
    dropout_rate = float(simu_params.get("dropout", 0.0))
    num_channels = int(simu_params.get("num_channels", 1))

    model = load_model(
        model_name=model_name,
        num_channels=num_channels,
        num_outputs=1,
        dropout_rate=dropout_rate,
        obj="Age"
    )

    state_dict = torch.load(state_dict_path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]

    model.load_state_dict(state_dict)
    model.to(device)
    return model, simu_params


def load_cascaded_pipeline(
    general_path: Path,
    child_path: Path,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> Tuple[CascadedAgeEstimator, dict]:
    """
    Resolves paths using pathlib, loads both models, and wraps them inside CascadedAgeEstimator.
    """
    print(f"Loading General Model from: {general_path.resolve()}")
    general_simu_params = {"model": "vgg19", "dropout": 0.3, "num_channels": 1}
    general_model, simu_params = load_single_model(general_path, general_simu_params, device)

    print(f"Loading Child Model from  : {child_path.resolve()}")
    child_simu_params = {"model": "vgg16", "dropout": 0.3, "num_channels": 1}
    child_model, _ = load_single_model(child_path, child_simu_params, device)

    pipeline = CascadedAgeEstimator(
        general_model=general_model,
        child_model=child_model,
        child_threshold=18.0,
    )
    pipeline.to(device)
    return pipeline, simu_params