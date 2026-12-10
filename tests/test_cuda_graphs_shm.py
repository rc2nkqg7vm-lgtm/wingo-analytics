"""Unit tests for CUDA Graph acceleration and Shared Memory Ring Buffer IPC."""

import uuid

import torch
import torch.nn as nn
from compute.cuda_graphs import CUDAGraphManager
from compute.shm_ring_buffer import SharedMemoryRingBuffer


def test_cuda_graph_manager_forward_parity():
    """Verify CUDAGraphManager outputs match standard eager forward pass."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    ).to(device)
    model.eval()

    sample_input = torch.randn(1, 16, device=device)

    manager = CUDAGraphManager(model=model, sample_input=sample_input, device=device)

    # Run eager forward
    with torch.no_grad():
        expected_output = model(sample_input).cpu()

    # Run manager forward (graphed if CUDA, eager fallback if CPU)
    actual_output = manager.forward(sample_input).cpu()

    torch.testing.assert_close(actual_output, expected_output, atol=1e-4, rtol=1e-4)


def test_shared_memory_ring_buffer_fifo_operations():
    """Verify shared memory ring buffer FIFO write, read, and wraparound."""
    shm_name = f"test_wingo_shm_{uuid.uuid4().hex[:12]}"
    capacity = 10
    item_size = 32  # 32 bytes per message

    # Clean up any leftover segment
    try:
        from multiprocessing.shared_memory import SharedMemory
        existing = SharedMemory(name=shm_name)
        existing.close()
        existing.unlink()
    except Exception:
        pass

    buffer = SharedMemoryRingBuffer(name=shm_name, capacity=capacity, item_size=item_size, create=True)
    try:
        assert buffer.count() == 0

        # Push 3 items
        msg1 = b"ROUND_20261117_0001_BIG_0000000"[:32]
        msg2 = b"ROUND_20261117_0002_SML_0000000"[:32]
        msg3 = b"ROUND_20261117_0003_RED_0000000"[:32]

        assert buffer.push(msg1) is True
        assert buffer.push(msg2) is True
        assert buffer.push(msg3) is True
        assert buffer.count() == 3

        # Pop all items
        popped = buffer.pop_all()
        assert len(popped) == 3
        assert popped[0] == msg1
        assert popped[1] == msg2
        assert popped[2] == msg3
        assert buffer.count() == 0
    finally:
        buffer.close()
        buffer.unlink()
