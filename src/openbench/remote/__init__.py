"""SSH infrastructure for remote execution (requires colm-openbench[remote]).

Path helpers remain available without paramiko for local GUI use.
"""


def _check_remote_deps():
    """Check that remote dependencies are available."""
    try:
        import paramiko  # noqa: F401
    except ImportError:
        raise ImportError(
            "Remote execution requires paramiko. Install with: pip install 'colm-openbench[remote]' (or install paramiko in your conda environment)"
        ) from None
