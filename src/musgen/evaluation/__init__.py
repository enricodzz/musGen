"""Evaluation: compare models with numbers instead of only by ear.

- ``sets``: equal-length excerpts from the MAESTRO token cache (reference) and from a model.
- ``metrics``: loss per token type, note statistics against real music, Fréchet distance,
  condition fidelity.
- ``probe``: a composer classifier on the hidden states of a frozen model.
- ``clamp2_embed``: CLaMP 2 embeddings for the Fréchet Music Distance; runs as a script in a
  separate environment, because it needs ``transformers``.
"""
