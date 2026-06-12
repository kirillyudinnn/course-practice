import torch

from .loss import elsa_loss
from .model import BeeFormerEncoder
from .utils import get_user_idx_recommendations, sample_items, save_checkpoint

from utils.utils import calc_val_metrics


class Trainer:
    """
    Trainer for BeeFormerEncoder.

    Wraps the training step from Algorithm 1 and the epoch loop that were
    previously implemented in src/models/beeformer/run.py.
    """

    def __init__(
        self,
        model: BeeFormerEncoder,
        item_texts: list[str],
        optimizer: torch.optim.Optimizer,
        user_batch_size: int,
        m: int,
        item_encode_batch_size: int,
        device: torch.device,
        logger=None,
    ) -> None:
        """
        Args:
            model: BeeFormerEncoder instance.
            item_texts: Raw descriptions for all catalogue items.
            optimizer: PyTorch optimizer attached to model.parameters().
            user_batch_size: Number of users processed per training step.
            m: Negative-sampling budget, items per step.
            item_encode_batch_size: Number of items encoded per sub-batch.
            device: CUDA/CPU device.
            logger: ClearML logger for scalar reporting.
        """
        self.model = model
        self.item_texts = item_texts
        self.optimizer = optimizer
        self.user_batch_size = user_batch_size
        self.m = m
        self.item_encode_batch_size = item_encode_batch_size
        self.device = device
        self.logger = logger

        self.model.to(self.device)

    def beeformer_step(self, X_batch: torch.Tensor) -> tuple[float, torch.Tensor]:
        """
        Single BeeFormer training step from Algorithm 1.

        The step uses two phases to avoid keeping the full Transformer graph
        for every selected item in memory:
        1. Encode selected items without Transformer gradients and backprop
           through the detached embedding matrix A.
        2. Re-encode selected items in small sub-batches and pass the saved
           gradient slices back through the Transformer.

        Args:
            X_batch: User interactions, shape (batch_users, n_items_full).

        Returns:
            loss_value: Scalar Python float.
            X_pred: Predicted interactions on selected items, detached.
        """
        n_items = X_batch.shape[1]

        selected_idx = sample_items(X_batch, n_items, self.m, self.device)
        X_sub = X_batch[:, selected_idx]
        selected_texts = [self.item_texts[i] for i in selected_idx.tolist()]

        tokenized_batches: list[dict[str, torch.Tensor]] = [
            self.model.tokenize(
                selected_texts[start: start + self.item_encode_batch_size],
            )
            for start in range(0, len(selected_texts), int(self.item_encode_batch_size))
        ]

        with torch.no_grad():
            A_list = [self.model(tok_batch) for tok_batch in tokenized_batches]
        A = torch.vstack(A_list)

        A = A.detach().requires_grad_(True)

        loss, X_pred = elsa_loss(X_sub, A)
        loss.backward()
        checkpoint = A.grad.clone()

        self.optimizer.zero_grad()
        offset = 0
        for tokenized in tokenized_batches:
            A_i = self.model(tokenized)
            sub_batch_size = A_i.shape[0]
            grad_slice = checkpoint[offset: offset + sub_batch_size]
            A_i.backward(gradient=grad_slice)
            offset += sub_batch_size

        self.optimizer.step()

        return loss.item(), X_pred.detach()

    def train_epoch(self, X: torch.Tensor, epoch: int | None = None) -> float:
        """
        One full training epoch over all users in random order.

        Args:
            X: Full interaction matrix, shape (n_users, n_items).
               Expected to be a dense float tensor on CPU; rows are moved to
               self.device batch by batch.

        Returns:
            Mean loss over all steps in the epoch.
        """
        self.model.train()
        n_users = X.shape[0]
        perm = torch.randperm(n_users)

        total_loss = 0.0
        n_steps = 0

        for step, start in enumerate(range(0, n_users, self.user_batch_size)):
            user_idx = perm[start: start + self.user_batch_size]
            X_batch = X[user_idx].to(self.device)

            step_loss, _ = self.beeformer_step(X_batch)

            if self.logger is not None:
                iteration = step if epoch is None else (epoch - 1) * self._num_steps(n_users) + step
                self.logger.report_scalar(
                    title="Step Loss",
                    series="Training Step Loss",
                    value=step_loss,
                    iteration=iteration,
                )

            total_loss += step_loss
            n_steps += 1

        return total_loss / n_steps if n_steps > 0 else 0.0

    def fit(
        self,
        train_matrix: torch.Tensor,
        train_user2items: dict[int, list[int]],
        val_user2items: dict[int, list[int]],
        baseline_metrics: dict[str, float],
        config,
        item_id2idx: dict,
    ) -> int:
        best_epoch = 0
        best_score = -float("inf")
        epochs_without_improvement = 0

        for epoch in range(1, config.training.num_epochs + 1):
            train_loss = self.train_epoch(train_matrix, epoch=epoch)

            if self.logger is not None:
                self.logger.report_scalar(
                    title="Epoch Loss",
                    series="Training Epoch Loss",
                    value=train_loss,
                    iteration=epoch,
                )

            val_recommendations = get_user_idx_recommendations(
                model=self.model,
                item_texts=self.item_texts,
                user_idx2items=train_user2items,
                n_items=len(item_id2idx),
                top_k=config.training.top_k,
                item_encode_batch_size=config.training.item_encode_batch_size,
                device=self.device,
                user_batch_size=config.training.batch_size,
            )
            val_metrics = calc_val_metrics(
                recommendations=val_recommendations,
                y_true=val_user2items,
                rec_k_items=config.training.top_k,
                n_items=len(item_id2idx),
            )

            if self.logger is not None:
                for name, value in val_metrics.items():
                    self.logger.report_scalar(
                        title=name,
                        series=f"Validation [BeeFormer] {name}",
                        value=value,
                        iteration=epoch,
                    )

                for name, value in baseline_metrics.items():
                    self.logger.report_scalar(
                        title=name,
                        series=f"Validation [top {config.training.top_k}] {name}",
                        value=value,
                        iteration=epoch,
                    )

            score = val_metrics[f"recall@{config.training.top_k}"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    model=self.model,
                    config=config,
                    item_id2idx=item_id2idx,
                    checkpoint_path=config.training.checkpoint_path,
                )
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= config.training.patience:
                break

        return best_epoch

    def fit_epochs(self, train_matrix: torch.Tensor, num_epochs: int) -> None:
        for epoch in range(1, num_epochs + 1):
            self.train_epoch(train_matrix, epoch=epoch)

    def _num_steps(self, n_users: int) -> int:
        return (n_users + self.user_batch_size - 1) // self.user_batch_size
