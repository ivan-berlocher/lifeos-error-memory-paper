"""
Persistent Error Memory - Python Reference Implementation

This is the Python binding for ICML experiments.
The canonical implementation is in TypeScript (LifeOS packages/learning-core).

Author: Ivan Berlocher
Version: 0.1.0
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional, Dict, Literal
from enum import Enum
import numpy as np
from collections import defaultdict
import random
import time


# =============================================================================
# Types
# =============================================================================

class ErrorType(str, Enum):
    CLASSIFICATION = "classification"
    PLANNING = "planning"
    HALLUCINATION = "hallucination"
    EXECUTION = "execution"
    TIMEOUT = "timeout"
    VALIDATION = "validation"
    UNKNOWN = "unknown"


SamplingStrategy = Literal[
    "uniform",
    "severity_weighted",
    "recency_weighted",
    "context_similarity",
    "failure_replay"
]


@dataclass
class ErrorEvent:
    """
    Represents a single error event in the system.
    
    Captures the full causal chain: context → action → output → failure
    """
    id: str
    timestamp: float
    context: Any
    action: Any
    output: Any
    error_value: float
    error_type: ErrorType
    severity: float  # [0, 1]
    target: Optional[Any] = None
    embedding: Optional[np.ndarray] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ErrorMemoryStats:
    """Statistics about the current state of error memory."""
    count: int
    avg_severity: float
    max_severity: float
    type_distribution: Dict[str, int]
    utilization: float


@dataclass
class ErrorMemoryConfig:
    """Configuration for ErrorMemory."""
    max_size: int = 1000
    decay_rate: float = 0.99
    min_severity_threshold: float = 0.01
    auto_decay: bool = False


# =============================================================================
# Error Memory
# =============================================================================

class ErrorMemory:
    """
    Persistent Error Memory for error-aware learning.
    
    Core Invariants:
    - I1: Errors are PERSISTENT (not consumed after replay)
    - I2: Errors are PRIORITIZED (by severity, recency, context similarity)
    - I3: Memory is BOUNDED (max size, controlled forgetting)
    - I4: Errors are CAUSAL (context → action → failure)
    
    Example:
        memory = ErrorMemory(ErrorMemoryConfig(max_size=500))
        
        # Record an error
        memory.record(ErrorEvent(
            id="err-001",
            timestamp=time.time(),
            context=input_data,
            action=prediction,
            output=output,
            error_value=0.8,
            error_type=ErrorType.CLASSIFICATION,
            severity=0.9,
        ))
        
        # Sample for learning
        errors = memory.sample(k=16, strategy="severity_weighted")
    """
    
    def __init__(self, config: Optional[ErrorMemoryConfig] = None):
        self.config = config or ErrorMemoryConfig()
        self._memory: List[ErrorEvent] = []
    
    def record(self, event: ErrorEvent) -> None:
        """Record a new error event into memory."""
        if not 0 <= event.severity <= 1:
            raise ValueError(f"Severity must be in [0, 1], got: {event.severity}")
        
        self._memory.append(event)
        
        # Enforce size limit (FIFO eviction)
        while len(self._memory) > self.config.max_size:
            self._memory.pop(0)
        
        # Optional auto-decay
        if self.config.auto_decay:
            self.decay()
    
    def decay(self) -> None:
        """Apply temporal decay to all error severities."""
        for event in self._memory:
            event.severity *= self.config.decay_rate
        
        # Remove errors below threshold
        self._memory = [
            e for e in self._memory 
            if e.severity >= self.config.min_severity_threshold
        ]
    
    def sample(
        self,
        k: int,
        strategy: SamplingStrategy = "uniform",
        context_embedding: Optional[np.ndarray] = None,
        temperature: float = 1.0,
        min_severity: Optional[float] = None,
        error_types: Optional[List[ErrorType]] = None
    ) -> List[ErrorEvent]:
        """
        Sample k errors from memory using the specified strategy.
        
        Args:
            k: Number of errors to sample
            strategy: Sampling strategy
            context_embedding: Current context embedding (for similarity-based)
            temperature: Softmax temperature (higher = more random)
            min_severity: Minimum severity threshold
            error_types: Filter by specific error types
        
        Returns:
            List of sampled error events
        """
        if not self._memory or k <= 0:
            return []
        
        # Apply filters
        candidates = self._memory
        
        if min_severity is not None:
            candidates = [e for e in candidates if e.severity >= min_severity]
        
        if error_types:
            candidates = [e for e in candidates if e.error_type in error_types]
        
        if not candidates:
            return []
        
        # Sample based on strategy
        if strategy == "uniform":
            return self._sample_uniform(candidates, k)
        elif strategy == "severity_weighted":
            return self._sample_severity_weighted(candidates, k, temperature)
        elif strategy == "recency_weighted":
            return self._sample_recency_weighted(candidates, k, temperature)
        elif strategy == "context_similarity":
            return self._sample_context_similarity(
                candidates, k, context_embedding, temperature
            )
        elif strategy == "failure_replay":
            return self._sample_failure_replay(candidates, k)
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")
    
    def _sample_uniform(
        self, candidates: List[ErrorEvent], k: int
    ) -> List[ErrorEvent]:
        """Random uniform sampling."""
        return random.sample(candidates, min(k, len(candidates)))
    
    def _sample_severity_weighted(
        self, candidates: List[ErrorEvent], k: int, temperature: float
    ) -> List[ErrorEvent]:
        """Sample weighted by severity."""
        severities = np.array([e.severity for e in candidates])
        probs = self._softmax(severities, temperature)
        indices = np.random.choice(
            len(candidates), size=min(k, len(candidates)), 
            replace=False, p=probs
        )
        return [candidates[i] for i in indices]
    
    def _sample_recency_weighted(
        self, candidates: List[ErrorEvent], k: int, temperature: float
    ) -> List[ErrorEvent]:
        """Sample weighted by recency."""
        now = time.time()
        max_age = max(now - e.timestamp for e in candidates)
        
        if max_age == 0:
            return self._sample_uniform(candidates, k)
        
        recency_scores = np.array([
            1 - (now - e.timestamp) / max_age for e in candidates
        ])
        probs = self._softmax(recency_scores, temperature)
        indices = np.random.choice(
            len(candidates), size=min(k, len(candidates)),
            replace=False, p=probs
        )
        return [candidates[i] for i in indices]
    
    def _sample_context_similarity(
        self,
        candidates: List[ErrorEvent],
        k: int,
        context_embedding: Optional[np.ndarray],
        temperature: float
    ) -> List[ErrorEvent]:
        """Sample by similarity to current context."""
        if context_embedding is None:
            return self._sample_severity_weighted(candidates, k, temperature)
        
        with_embeddings = [e for e in candidates if e.embedding is not None]
        if not with_embeddings:
            return self._sample_severity_weighted(candidates, k, temperature)
        
        similarities = np.array([
            self._cosine_similarity(e.embedding, context_embedding)
            for e in with_embeddings
        ])
        probs = self._softmax(similarities, temperature)
        indices = np.random.choice(
            len(with_embeddings), size=min(k, len(with_embeddings)),
            replace=False, p=probs
        )
        return [with_embeddings[i] for i in indices]
    
    def _sample_failure_replay(
        self, candidates: List[ErrorEvent], k: int
    ) -> List[ErrorEvent]:
        """Sample from repeated failure groups."""
        # For now, fallback to severity-weighted
        # Full implementation would group by context similarity
        return self._sample_severity_weighted(candidates, k, 1.0)
    
    @staticmethod
    def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Compute softmax with temperature."""
        x = x / temperature
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    
    def get_all(self) -> List[ErrorEvent]:
        """Get all stored error events."""
        return list(self._memory)
    
    def get_by_type(self, error_type: ErrorType) -> List[ErrorEvent]:
        """Get errors filtered by type."""
        return [e for e in self._memory if e.error_type == error_type]
    
    def clear(self) -> None:
        """Clear all stored errors."""
        self._memory = []
    
    def stats(self) -> ErrorMemoryStats:
        """Get current memory statistics."""
        if not self._memory:
            return ErrorMemoryStats(
                count=0,
                avg_severity=0.0,
                max_severity=0.0,
                type_distribution={},
                utilization=0.0
            )
        
        severities = [e.severity for e in self._memory]
        type_dist = defaultdict(int)
        for e in self._memory:
            type_dist[e.error_type.value] += 1
        
        return ErrorMemoryStats(
            count=len(self._memory),
            avg_severity=np.mean(severities),
            max_severity=np.max(severities),
            type_distribution=dict(type_dist),
            utilization=len(self._memory) / self.config.max_size
        )
    
    def __len__(self) -> int:
        return len(self._memory)


# =============================================================================
# Error-Conditioned Update
# =============================================================================

def error_conditioned_update(
    model,
    optimizer,
    loss_fn,
    current_batch,
    error_memory: ErrorMemory,
    error_weight: float = 0.1,
    error_sample_size: int = 16,
    sampling_strategy: SamplingStrategy = "severity_weighted"
):
    """
    Perform an error-conditioned learning update.
    
    The update rule is:
    θ ← θ − η∇L(x_t) − λ Σ_{e ∈ errors} ∇L(e.context)
    
    Args:
        model: The model to update
        optimizer: The optimizer
        loss_fn: Loss function
        current_batch: Current training batch (x, y)
        error_memory: ErrorMemory instance
        error_weight: Weight for error memory term (λ)
        error_sample_size: Number of errors to sample (k)
        sampling_strategy: Strategy for sampling errors
    
    Returns:
        Dictionary with loss values
    """
    import torch  # Lazy import for non-PyTorch users
    
    x, y = current_batch
    
    # Standard forward pass
    optimizer.zero_grad()
    output = model(x)
    loss = loss_fn(output, y)
    
    # Sample and add error memory term
    errors = error_memory.sample(error_sample_size, sampling_strategy)
    
    error_loss = 0.0
    if errors:
        for e in errors:
            error_context = torch.tensor(e.context, dtype=torch.float32)
            error_context = error_context.unsqueeze(0) if error_context.dim() == 1 else error_context
            error_output = model(error_context)
            # Use original output as "negative target" to push away from
            error_loss += loss_fn(error_output, error_output.detach())
        
        error_loss = error_loss / len(errors)
    
    # Combined loss
    total_loss = loss + error_weight * error_loss
    total_loss.backward()
    optimizer.step()
    
    return {
        "loss": loss.item(),
        "error_loss": error_loss if isinstance(error_loss, float) else error_loss.item(),
        "total_loss": total_loss.item(),
        "errors_used": len(errors)
    }


# =============================================================================
# Utility Functions
# =============================================================================

def create_error_event(
    context: Any,
    action: Any,
    output: Any,
    error_value: float,
    error_type: ErrorType = ErrorType.UNKNOWN,
    target: Optional[Any] = None,
    embedding: Optional[np.ndarray] = None
) -> ErrorEvent:
    """Convenience function to create an error event."""
    import uuid
    
    severity = min(1.0, max(0.0, error_value))  # Normalize to [0, 1]
    
    return ErrorEvent(
        id=str(uuid.uuid4()),
        timestamp=time.time(),
        context=context,
        action=action,
        output=output,
        target=target,
        error_value=error_value,
        error_type=error_type,
        severity=severity,
        embedding=embedding
    )


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    # Demo
    memory = ErrorMemory(ErrorMemoryConfig(max_size=100))
    
    # Record some errors
    for i in range(20):
        event = create_error_event(
            context=np.random.randn(10),
            action=f"action_{i}",
            output=f"output_{i}",
            error_value=np.random.random(),
            error_type=ErrorType.CLASSIFICATION,
            embedding=np.random.randn(64)
        )
        memory.record(event)
    
    # Sample errors
    sampled = memory.sample(k=5, strategy="severity_weighted")
    print(f"Sampled {len(sampled)} errors")
    
    # Get stats
    stats = memory.stats()
    print(f"Memory stats: {stats}")
