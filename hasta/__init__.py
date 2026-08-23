"""Hasta - computer-vision recognition of Kathak hand gestures.

Note: mediapipe prints several INFO/WARNING lines to stderr when it loads and
when the graph starts ("oneDNN custom operations are on", "Feedback manager
requires a model with a single signature inference", ...). They come from its
C++ layer before Python logging is configured, so they cannot be switched off
from here. They are harmless -- ignore them.
"""

__version__ = "0.1.0"
