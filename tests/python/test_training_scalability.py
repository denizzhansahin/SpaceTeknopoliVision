"""SpaceTeknopoliVision - Phase Y7 Training Scalability & Precision Tests.

Tests:
1. RunStateMachine lifecycle transitions, invalid transition guards, and serialization.
2. AtomicCheckpointManager atomic saves, top-K retention, and deterministic resume equivalence.
3. PrecisionPolicy and DynamicGradScaler with NaN/Inf step skipping and backoff.
4. GradientAccumulator with 1/N loss scaling and clip_gradients.
5. ActivationCheckpointing forward and backward equivalence.
6. DistributedStrategy single-process fallback and DDP strategy contracts.

Zero external vision library dependencies.
"""

import os
from pathlib import Path
import tempfile
import pytest
import torch
import torch.nn as nn

from spaceteknopolivision.training.run_state import (
    TrainingRunState,
    InvalidStateTransitionError,
    RunStateMachine,
)
from spaceteknopolivision.training.checkpoint_manager import (
    CheckpointMetadata,
    AtomicCheckpointManager,
)
from spaceteknopolivision.training.precision_policy import (
    PrecisionMode,
    PrecisionPolicy,
    DynamicGradScaler,
)
from spaceteknopolivision.training.gradient_utils import (
    GradientAccumulator,
    clip_gradients,
)
from spaceteknopolivision.training.activation_checkpointing import (
    CheckpointedBlock,
    ActivationCheckpointPolicy,
)
from spaceteknopolivision.training.distributed import (
    SingleProcessStrategy,
    DistributedDataParallelStrategy,
)


class SimpleMLP(nn.Module):
    """Deterministic tiny model for unit testing."""
    def __init__(self, in_features: int = 4, hidden: int = 8, out_features: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


class TestRunStateMachine:
    def test_valid_lifecycle_progression(self):
        sm = RunStateMachine(run_id="run_001")
        assert sm.current_state == TrainingRunState.CREATED
        assert not sm.is_terminal

        sm.transition_to(TrainingRunState.PREFLIGHTED, reason="Hardware verified")
        assert sm.current_state == TrainingRunState.PREFLIGHTED

        sm.transition_to(TrainingRunState.DATA_VALIDATED, reason="Data integrity checked")
        assert sm.current_state == TrainingRunState.DATA_VALIDATED

        sm.transition_to(TrainingRunState.MODEL_BUILT, reason="Model initialized")
        assert sm.current_state == TrainingRunState.MODEL_BUILT

        sm.transition_to(TrainingRunState.TRAINING, reason="Epoch 1 started")
        assert sm.current_state == TrainingRunState.TRAINING

        sm.transition_to(TrainingRunState.VALIDATING, reason="Mid-epoch eval")
        sm.transition_to(TrainingRunState.CHECKPOINTED, reason="Saved step 100")
        sm.transition_to(TrainingRunState.TRAINING, reason="Epoch 2 started")

        sm.transition_to(TrainingRunState.FINAL_EVALUATION, reason="Training completed")
        sm.transition_to(TrainingRunState.EXPORT_VALIDATION, reason="STVM export check")
        sm.transition_to(TrainingRunState.PROMOTED, reason="Model met all gates")

        assert sm.current_state == TrainingRunState.PROMOTED
        assert sm.is_terminal

    def test_invalid_lifecycle_transition_raises(self):
        sm = RunStateMachine(run_id="run_err")
        # Direct CREATED -> TRAINING is forbidden (must preflight and validate)
        with pytest.raises(InvalidStateTransitionError):
            sm.transition_to(TrainingRunState.TRAINING)

        # Transition to valid state
        sm.transition_to(TrainingRunState.PREFLIGHTED)
        # Direct PREFLIGHTED -> PROMOTED is forbidden
        with pytest.raises(InvalidStateTransitionError):
            sm.transition_to(TrainingRunState.PROMOTED)

    def test_interrupted_and_resume(self):
        sm = RunStateMachine()
        sm.transition_to(TrainingRunState.PREFLIGHTED)
        sm.transition_to(TrainingRunState.DATA_VALIDATED)
        sm.transition_to(TrainingRunState.MODEL_BUILT)
        sm.transition_to(TrainingRunState.TRAINING)

        # Interrupt due to preemption or SIGINT
        sm.transition_to(TrainingRunState.INTERRUPTED, reason="Preemption signal")
        assert sm.current_state == TrainingRunState.INTERRUPTED
        assert not sm.is_terminal

        # Resume execution
        sm.transition_to(TrainingRunState.TRAINING, reason="Resumed from checkpoint")
        assert sm.current_state == TrainingRunState.TRAINING

    def test_terminal_state_cannot_transition(self):
        sm = RunStateMachine()
        sm.transition_to(TrainingRunState.REJECTED, reason="Inf loss detected")
        assert sm.is_terminal
        with pytest.raises(InvalidStateTransitionError):
            sm.transition_to(TrainingRunState.TRAINING)

    def test_serialization_roundtrip(self):
        sm = RunStateMachine(run_id="run_persist")
        sm.transition_to(TrainingRunState.PREFLIGHTED, reason="Preflight OK")
        data = sm.to_dict()

        restored = RunStateMachine.from_dict(data)
        assert restored.run_id == "run_persist"
        assert restored.current_state == TrainingRunState.PREFLIGHTED
        assert len(restored.history) == 2


class TestAtomicCheckpointManager:
    def test_save_and_load_roundtrip(self, tmp_path):
        mgr = AtomicCheckpointManager(checkpoint_dir=tmp_path, max_to_keep=3, metric_mode="min")
        model = SimpleMLP()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        saved_path = mgr.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=1,
            step=10,
            metric_value=0.45,
        )

        assert Path(saved_path).is_file()
        assert not any(f.name.endswith(".tmp") for f in tmp_path.iterdir())

        # Load into separate model
        model_loaded = SimpleMLP()
        opt_loaded = torch.optim.SGD(model_loaded.parameters(), lr=0.01)
        bundle = mgr.load_checkpoint(saved_path, model=model_loaded, optimizer=opt_loaded)

        assert bundle["metadata"]["step"] == 10
        for p1, p2 in zip(model.parameters(), model_loaded.parameters()):
            assert torch.equal(p1, p2)

    def test_top_k_retention_and_best_checkpoint(self, tmp_path):
        mgr = AtomicCheckpointManager(checkpoint_dir=tmp_path, max_to_keep=2, metric_mode="min")
        model = SimpleMLP()

        # Step 1: loss 0.8
        mgr.save_checkpoint(model=model, step=1, metric_value=0.8)
        # Step 2: loss 0.5 (new best)
        mgr.save_checkpoint(model=model, step=2, metric_value=0.5)
        # Step 3: loss 0.6 (worse than step 2, better than step 1)
        mgr.save_checkpoint(model=model, step=3, metric_value=0.6)

        # Max to keep is 2: step 1 (loss 0.8) should be pruned
        ckpts = mgr.list_checkpoints()
        assert len(ckpts) == 2
        retained_steps = [c.step for c in ckpts]
        assert 1 not in retained_steps
        assert 2 in retained_steps
        assert 3 in retained_steps

        # best.pt must exist and correspond to step 2 (metric 0.5)
        best_pt = tmp_path / "best.pt"
        assert best_pt.is_file()
        best_bundle = mgr.load_checkpoint(best_pt)
        assert best_bundle["metadata"]["metric_value"] == 0.5

    def test_deterministic_resume_equivalence(self, tmp_path):
        def make_model():
            return SimpleMLP(in_features=4, hidden=6, out_features=2)

        def make_opt(m):
            return torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)

        # Create deterministic synthetic batch steps
        torch.manual_seed(999)
        data_steps = [
            (torch.randn(8, 4), torch.randn(8, 2))
            for _ in range(10)
        ]

        equivalent = AtomicCheckpointManager.verify_resume_equivalence(
            model_fn=make_model,
            optimizer_fn=make_opt,
            data_steps=data_steps,
            temp_dir=tmp_path / "resume_test",
            num_steps=10,
            checkpoint_step=5,
            tolerance=1e-5,
        )
        assert equivalent is True


class TestPrecisionPolicyAndGradScaler:
    def test_precision_mode_properties(self):
        p_fp32 = PrecisionPolicy(PrecisionMode.FP32)
        assert not p_fp32.is_mixed_precision
        assert p_fp32.torch_dtype == torch.float32

        p_fp16 = PrecisionPolicy(PrecisionMode.FP16)
        assert p_fp16.is_mixed_precision
        assert p_fp16.torch_dtype == torch.float16

        p_bf16 = PrecisionPolicy("BF16")
        assert p_bf16.is_mixed_precision
        assert p_bf16.torch_dtype == torch.bfloat16

    def test_dynamic_grad_scaler_step_success(self):
        scaler = DynamicGradScaler(init_scale=1024.0, growth_interval=2, growth_factor=2.0)
        model = SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)

        x = torch.randn(4, 4)
        loss = model(x).sum()
        scaled = scaler.scale_loss(loss)
        scaled.backward()

        # Step 1: finite gradients
        success = scaler.step(opt, model)
        assert success is True
        assert scaler.successful_steps == 1
        assert scaler.scale == 1024.0

        # Step 2: finite gradients -> triggers growth
        opt.zero_grad()
        loss2 = model(x).sum()
        scaler.scale_loss(loss2).backward()
        success2 = scaler.step(opt, model)
        assert success2 is True
        assert scaler.successful_steps == 0
        assert scaler.scale == 2048.0

    def test_dynamic_grad_scaler_nan_backoff_and_skip(self):
        scaler = DynamicGradScaler(init_scale=2048.0, backoff_factor=0.5)
        model = SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)

        # Store initial weight
        initial_weight = model.fc1.weight.clone()

        x = torch.randn(4, 4)
        loss = model(x).sum()
        scaler.scale_loss(loss).backward()

        # Inject NaN into gradient buffer
        with torch.no_grad():
            model.fc1.weight.grad[0, 0] = float("nan")

        # Step should detect NaN, skip optimizer step, and halve scale
        stepped = scaler.step(opt, model)
        assert stepped is False
        assert scaler.scale == 1024.0
        assert scaler.skipped_steps == 1
        assert scaler.successful_steps == 0

        # Weights must be completely unmodified
        assert torch.equal(model.fc1.weight, initial_weight)


class TestGradientAccumulatorAndClipping:
    def test_gradient_accumulation_step_cadence(self):
        accum = GradientAccumulator(accumulation_steps=3, loss_scaling=True)
        assert accum.micro_step == 0
        assert accum.completed_steps == 0

        model = SimpleMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)

        for i in range(1, 4):
            x = torch.randn(4, 4)
            loss = model(x).sum()
            accum.backward(loss)
            assert accum.micro_step == i

            if i < 3:
                assert not accum.should_step()
                did_step = accum.step_optimizer(opt, model=model)
                assert did_step is False
            else:
                assert accum.should_step()
                did_step = accum.step_optimizer(opt, model=model)
                assert did_step is True

        assert accum.completed_steps == 1

    def test_clip_gradients(self):
        model = SimpleMLP()
        x = torch.randn(4, 4)
        loss = model(x).sum()
        loss.backward()

        # Artificially amplify gradient to test clipping
        with torch.no_grad():
            model.fc1.weight.grad.mul_(1000.0)

        norm_before = clip_gradients(model, max_norm=1.0)
        assert norm_before > 1.0

        # Check total norm after clipping is <= 1.0 + eps
        total_sq = sum(p.grad.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None)
        assert total_sq ** 0.5 <= 1.0001


class TestActivationCheckpointing:
    def test_checkpointed_block_equivalence(self):
        block = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )
        ckpt_block = CheckpointedBlock(block, enabled=True)

        torch.manual_seed(42)
        x1 = torch.randn(4, 8, requires_grad=True)
        torch.manual_seed(42)
        x2 = torch.randn(4, 8, requires_grad=True)

        out1 = block(x1)
        out2 = ckpt_block(x2)
        assert torch.allclose(out1, out2, atol=1e-6)

        out1.sum().backward()
        out2.sum().backward()
        assert torch.allclose(x1.grad, x2.grad, atol=1e-6)

    def test_activation_checkpoint_policy(self):
        class DeepNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.Sequential(
                    nn.Linear(4, 4),
                    nn.Linear(4, 4),
                )
            def forward(self, x):
                return self.blocks(x)

        net = DeepNet()
        policy = ActivationCheckpointPolicy(enabled=True)
        wrapped = policy.wrap_module(net)

        for child in wrapped.blocks:
            assert isinstance(child, CheckpointedBlock)


class TestDistributedStrategies:
    def test_single_process_strategy(self):
        strat = SingleProcessStrategy()
        assert strat.rank == 0
        assert strat.world_size == 1
        assert strat.local_rank == 0
        assert strat.is_main_process is True
        assert strat.is_distributed is False

        tensor = torch.tensor([1.0, 2.0, 3.0])
        reduced = strat.all_reduce(tensor, op="sum")
        assert torch.equal(reduced, tensor)

        model = SimpleMLP()
        wrapped = strat.wrap_model(model)
        assert wrapped is model

    def test_distributed_data_parallel_strategy_uninitialized(self):
        strat = DistributedDataParallelStrategy(backend="gloo", rank=0, world_size=1, local_rank=0)
        assert strat.rank == 0
        assert strat.world_size == 1
        assert strat.is_main_process is True
        assert strat.is_distributed is False

        tensor = torch.tensor([5.0, 10.0])
        assert torch.equal(strat.all_reduce(tensor), tensor)
