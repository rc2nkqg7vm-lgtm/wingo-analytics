"""CUDA Graph Acceleration Manager.

Warms up, captures, and replays static CUDA graphs via torch.cuda.CUDAGraph
for sub-500 microsecond forward pass dispatch on NVIDIA GPUs with graceful CPU fallback.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional, Union

import torch
import torch.nn as nn

logger = logging.getLogger("wingo_cuda_graphs")


class CUDAGraphManager:
    """Manages static CUDA graph capture and replay for PyTorch models."""

    def __init__(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.is_graphed = False

        self.static_input = sample_input.clone().detach().to(self.device)
        self.static_output: Optional[torch.Tensor] = None
        self.cuda_graph: Optional[torch.cuda.CUDAGraph] = None

        if self.is_cuda:
            self._capture_graph()

    def _capture_graph(self) -> None:
        """Warm up model and capture static execution graph."""
        try:
            self.model.eval()
            cur_stream = torch.cuda.current_stream(device=self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(cur_stream)

            with torch.cuda.stream(stream), torch.no_grad():
                # Warmup passes (CUDA graph capture requires warm caches and allocations)
                for _ in range(3):
                    _ = self.model(self.static_input)
                stream.synchronize()

                # Graph capture
                self.cuda_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.cuda_graph, stream=stream):
                    self.static_output = self.model(self.static_input)

            cur_stream.wait_stream(stream)
            self.is_graphed = True
            logger.info("CUDA Graph successfully captured for %s", self.model.__class__.__name__)
        except Exception as e:
            logger.warning("CUDA Graph capture failed (falling back to eager): %s", e)
            self.is_graphed = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass via CUDA graph replay or eager fallback."""
        x_dev = x.to(self.device)
        if self.is_graphed and self.cuda_graph is not None and self.static_output is not None:
            if x_dev.shape == self.static_input.shape and x_dev.dtype == self.static_input.dtype:
                with self._lock:
                    self.static_input.copy_(x_dev)
                    self.cuda_graph.replay()
                    return self.static_output.clone()

        # Eager execution fallback
        with torch.no_grad():
            return self.model(x_dev)
