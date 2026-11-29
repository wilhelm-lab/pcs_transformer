"""Silent start of worker processes spawned by utils.inference_utils.run_inference().

Lives outside of `utils` on purpose: importing anything from `utils` already imports dlomix, which
prints a banner (backend warning + feature extractor overview) at import. A spawned worker is a fresh
Python process, so without this it would repeat that banner once per worker.

Author: Ayla Schröder
"""

import contextlib
import io
import sys


def silent_import_utils() -> None:
    """ProcessPoolExecutor initializer: import pcs_transformer.utils with stdout & stderr captured.

    If the import fails, the captured output is passed on to stderr first, so real errors stay visible.
    """
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            import pcs_transformer.utils  # noqa: F401
    except BaseException:
        sys.stderr.write(captured.getvalue())
        raise
