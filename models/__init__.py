"""Model definitions for Age Estimation."""

from torch import nn
from abc import ABC, abstractmethod

import torch

class Model(nn.Module, ABC):
    """Base class for all model architectures."""

    def __init__(self, model_name: str, num_channels: int = 3, num_outputs: int = 1, dropout_rate: float = 0.3, freezed: bool = False, obj: str = "VAD"):
        """
        Initializes the Model class.
        
        Args:
            model_name (str): Name of the model architecture (e.g., "vgg16").
            num_channels (int): Number of input channels (default: 1 for grayscale images).
            num_outputs (int): Number of outputs for regression (default: 1).
            dropout_rate (float): Dropout rate for regularization (default: 0.3).
            freezed (bool): Whether to freeze the backbone layers (default: False).
        """
        super().__init__()
        self.model_name = model_name
        self.num_channels = num_channels
        self.num_outputs = num_outputs
        self.dropout_rate = dropout_rate
        self.freezed = freezed
        self.obj = obj

        self.backbone = self.initialize_backbone()
        self.set_classifier()
        if self.freezed:
            self.freeze_backbone()  # Freeze the backbone if specified

    @abstractmethod
    def initialize_backbone(self) -> nn.Module:
        """Must return the backbone model (e.g., VGG, ResNet, etc.) as an nn.Module."""
        pass

    @abstractmethod
    def set_classifier(self):
        """
        Must create self.head (nn.Module) and attach it.
        Can also modify self.backbone if needed (e.g., removing old FC).
        """
        pass

    def freeze_backbone(self):
        """
        Default implementation to freeze the backbone layers of the model, preventing them from being updated during training.
        Subclasses can override this method if they have a different way of freezing the backbone.
        """
        if self.backbone is None:
            raise RuntimeError("The backbone model is not defined. Please implement it in a subclass.")
        for param in self.backbone.parameters():
            param.requires_grad = False
        if self.head is not None:
            for param in self.head.parameters():
                param.requires_grad = True  # Ensure the head is trainable
        
    def forward(self, x):
        """Defines the forward pass of the model."""
        x = self.backbone(x)
        if self.head is None:
            raise RuntimeError("Head not defined. Please implement set_classifier() in the subclass.")
        return self.head(x)


class RegressionHead(nn.Sequential):
    def __init__(self, in_features, hidden_features, out_features, dropout_rate, obj: str = "VAD"):
        self.obj = obj
        if obj == "VAD":
            super().__init__(
                nn.Linear(in_features, hidden_features),
                nn.BatchNorm1d(hidden_features),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_features, out_features), 
            )


            nn.init.xavier_uniform_(self[-1].weight)
            nn.init.constant_(self[-1].bias, 0.0)
        elif obj == "Age":
            super().__init__(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, hidden_features),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_features, out_features)
        )
        else:
            raise ValueError("Unsupported object type. Please choose 'VAD' or 'Age'.")

    def forward(self, x):
        return 1.1 * torch.tanh(super().forward(x)) if self.obj == "VAD" else super().forward(x)