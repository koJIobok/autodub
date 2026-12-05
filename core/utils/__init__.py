# use try-except to avoid error when installing
try:
    from .ask_gpt import ask_gpt
    from .decorator import except_handler, check_file_exists
    from .config_utils import load_key, update_key, get_joiner
    from rich import print as rprint
except ImportError:
    pass


def check_cancel():
    """Cooperative cancellation hook for long-running core loops.

    Imported lazily so core modules stay usable from the CLI, where no runner
    exists and this is a no-op.
    """
    try:
        from core.pipeline.runner import StageRunner
    except Exception:
        return
    StageRunner.check_cancel()


__all__ = [
    "ask_gpt",
    "except_handler",
    "check_file_exists",
    "load_key",
    "update_key",
    "rprint",
    "get_joiner",
    "check_cancel",
]