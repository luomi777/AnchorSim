"""AnchorSim probing eval.

Measures whether a latent visual reasoning model relies on the visual tokens
it emits while reasoning: we greedily decode a trajectory, then rescore the
log-prob of the model's own answer span (teacher forcing) after perturbing
the vision channel or the reasoning-text channel of that trajectory.
"""

__version__ = "0.1.0"
