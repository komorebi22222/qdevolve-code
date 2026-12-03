"""MCTF MARL public entry points and prototype compatibility helpers.

The supported training CLI delegates to the benchmark-aligned implementation
under ``benchmarks.multi_agent.pyquaticus.ctf.marl``.
"""

from .models import MLPPolicy, QMixer

__all__ = ["MLPPolicy", "QMixer"]
