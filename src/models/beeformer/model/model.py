import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


def pool(
    hidden_state: torch.Tensor,
    mask: torch.Tensor,
    pooling_method: str = "mean",
) -> torch.Tensor:
    if pooling_method == "mean":
        s = torch.sum(hidden_state * mask.unsqueeze(-1).float(), dim=1)
        d = mask.sum(axis=1, keepdim=True).float()
        return s / d
    if pooling_method == "cls":
        return hidden_state[:, 0]

    raise ValueError(f"Unsupported pooling_method={pooling_method}")


class BeeFormerEncoder(nn.Module):
    """
    HuggingFace Transformer encoder used as the item embedding backbone in beeFormer.

    Wraps any HuggingFace model with a pooling layer on top. The resulting
    module is a standard nn.Module, so any PyTorch optimizer can be applied to
    its trainable parameters.

    Usage:
        model_name_hg = "sergeyzh/rubert-mini-frida"
        encoder = BeeFormerEncoder(model_name_hg)
    """

    def __init__(
        self,
        model_name_hg: str,
        device: torch.device,
        trainable_last_n_layers: int = 3,
        pooling_method: str = "mean",
    ) -> None:
        super().__init__()
        self.device = device
        self.trainable_last_n_layers = trainable_last_n_layers
        self.pooling_method = pooling_method
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_hg)
        self.model = AutoModel.from_pretrained(model_name_hg).to(self.device)
        self._freeze_except_last_layers(trainable_last_n_layers)

    def _freeze_except_last_layers(
        self,
        trainable_last_n_layers: int,
    ) -> None:
        if trainable_last_n_layers < 1:
            raise ValueError("trainable_last_n_layers must be greater than 0")

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        encoder_layers = self._get_encoder_layers(self.model)
        if trainable_last_n_layers > len(encoder_layers):
            raise ValueError(
                "trainable_last_n_layers cannot be greater than total "
                f"encoder layers: {len(encoder_layers)}"
            )

        for layer in encoder_layers[-trainable_last_n_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    @staticmethod
    def _get_encoder_layers(auto_model: nn.Module) -> nn.ModuleList:
        candidates = (
            ("encoder", "layer"),
            ("bert", "encoder", "layer"),
            ("roberta", "encoder", "layer"),
            ("distilbert", "transformer", "layer"),
            ("base_model", "encoder", "layer"),
        )

        for path in candidates:
            module = auto_model
            for attr in path:
                module = getattr(module, attr, None)
                if module is None:
                    break
            if isinstance(module, nn.ModuleList):
                return module

        raise ValueError(
            "Could not find transformer encoder layers for partial unfreeze"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the output item embeddings."""
        return self.model.config.hidden_size

    def tokenize(
        self,
        texts: list[str],
    ) -> dict[str, torch.Tensor]:
        """
        Tokenize a list of text strings and move all tensors to *device*.

        Args:
            texts:  list of raw text strings
            device: target device for the returned tensors

        Returns:
            dict with keys such as 'input_ids', 'attention_mask', etc.
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def forward(self, tokenized: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Encode a batch of pre-tokenized items into embedding vectors.

        Args:
            tokenized: output of :meth:`tokenize`

        Returns:
            embeddings: shape (batch_size, embedding_dim)
        """
        output = self.model(**tokenized)
        return pool(
            hidden_state=output.last_hidden_state,
            mask=tokenized["attention_mask"],
            pooling_method=self.pooling_method,
        )
