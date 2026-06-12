from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

BeeformerSplitStrategy = Literal["global-time-split", "leave-one-out"]
BeeformerPoolingMethod = Literal["mean", "cls"]


@dataclass(frozen=True)
class BeeformerDataConfig:
    """Конфигурация данных для обучения BeeFormer."""

    raw_interactions_table: str
    raw_user_features_table: str
    raw_item_features_table: str
    content_table: str
    user_id_col: str
    item_id_col: str
    event_col: str
    timestamp_col: str
    interactions_last_date: str
    interaction_period_days: int
    min_uc: int
    min_ic: int
    event_types: list[str]
    extra_filters: dict[str, Any]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BeeformerDataConfig":
        return cls(
            raw_interactions_table=payload["interactions_table"],
            raw_user_features_table=payload["user_features_table"],
            raw_item_features_table=payload["item_features_table"],
            content_table=payload["content_table"],
            user_id_col=payload["user_id_col"],
            item_id_col=payload["item_id_col"],
            event_col=payload["event_col"],
            timestamp_col=payload["timestamp_col"],
            interactions_last_date=payload["interactions_last_date"],
            event_types=payload["event_types"],
            extra_filters=payload["extra_filters"],
            interaction_period_days=payload["interaction_period_days"],
            min_uc=payload["min_uc"],
            min_ic=payload["min_ic"],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "interactions_table": self.raw_interactions_table,
            "user_features_table": self.raw_user_features_table,
            "item_features_table": self.raw_item_features_table,
            "content_table": self.content_table,
            "user_id_col": self.user_id_col,
            "item_id_col": self.item_id_col,
            "event_col": self.event_col,
            "timestamp_col": self.timestamp_col,
            "interactions_last_date": self.interactions_last_date,
            "event_types": self.event_types,
            "extra_filters": self.extra_filters,
            "interaction_period_days": self.interaction_period_days,
            "min_uc": self.min_uc,
            "min_ic": self.min_ic,
        }


@dataclass
class BeeformerEncoderConfig:
    """Параметры текстового encoder BeeFormer."""

    model_name_hg: str = "sergeyzh/rubert-mini-frida"
    trainable_last_n_layers: int = 3
    pooling_method: BeeformerPoolingMethod = "mean"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BeeformerEncoderConfig":
        if not payload:
            return cls()
        config = cls(
            model_name_hg=payload.get("model_name_hg", cls.model_name_hg),
            trainable_last_n_layers=payload.get(
                "trainable_last_n_layers",
                cls.trainable_last_n_layers,
            ),
            pooling_method=payload.get("pooling_method", cls.pooling_method),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.trainable_last_n_layers < 1:
            raise ValueError("trainable_last_n_layers must be greater than 0")
        if self.pooling_method not in {"mean", "cls"}:
            raise ValueError("pooling_method must be one of: mean, cls")

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name_hg": self.model_name_hg,
            "trainable_last_n_layers": self.trainable_last_n_layers,
            "pooling_method": self.pooling_method,
        }


@dataclass
class BeeformerTrainingConfig:
    """Параметры обучения BeeFormer."""

    batch_size: int = 64
    item_encode_batch_size: int = 128
    m: int = 1024
    learning_rate: float = 1e-5
    num_epochs: int = 3
    patience: int = 3
    top_k: int = 40
    device: str = "cuda"
    checkpoint_path: str = "./models/best_weights.pt"
    full_retrain: bool = False
    split_strategy: BeeformerSplitStrategy = "leave-one-out"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BeeformerTrainingConfig":
        if not payload:
            return cls()

        config = cls(
            batch_size=payload.get("batch_size", cls.batch_size),
            item_encode_batch_size=payload.get(
                "item_encode_batch_size",
                cls.item_encode_batch_size,
            ),
            m=payload.get("m", cls.m),
            learning_rate=payload.get("learning_rate", cls.learning_rate),
            num_epochs=payload.get("num_epochs", cls.num_epochs),
            patience=payload.get("patience", cls.patience),
            top_k=payload.get("top_k", cls.top_k),
            device=payload.get("device", cls.device),
            checkpoint_path=payload.get("checkpoint_path", cls.checkpoint_path),
            full_retrain=payload.get("full_retrain", cls.full_retrain),
            split_strategy=payload.get("split_strategy", cls.split_strategy),
        )
        config.validate()
        return config

    def validate(self) -> None:
        valid_strategies = {"global-time-split", "leave-one-out"}
        if self.split_strategy not in valid_strategies:
            raise ValueError(
                f"Invalid BeeFormer split_strategy={self.split_strategy}. "
                f"Allowed values: {sorted(valid_strategies)}."
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "item_encode_batch_size": self.item_encode_batch_size,
            "m": self.m,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "patience": self.patience,
            "top_k": self.top_k,
            "device": self.device,
            "checkpoint_path": self.checkpoint_path,
            "full_retrain": self.full_retrain,
            "split_strategy": self.split_strategy,
        }


@dataclass(frozen=True)
class BeeformerModelConfig:
    """Конфигурация BeeFormer для сохранения в HDFS."""

    generator_name: str
    n_candidates: int
    save_aerospike: bool
    model: BeeformerEncoderConfig = field(default_factory=lambda: BeeformerEncoderConfig())
    training: BeeformerTrainingConfig = field(default_factory=lambda: BeeformerTrainingConfig())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BeeformerModelConfig":
        return cls(
            generator_name=payload["name"],
            n_candidates=payload["n_candidates"],
            save_aerospike=payload.get("save_aerospike", False),
            model=BeeformerEncoderConfig.from_dict(payload.get("model", {})),
            training=BeeformerTrainingConfig.from_dict(payload.get("training", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.generator_name,
            "n_candidates": self.n_candidates,
            "save_aerospike": self.save_aerospike,
            "model": self.model.as_dict(),
            "training": self.training.as_dict(),
        }
