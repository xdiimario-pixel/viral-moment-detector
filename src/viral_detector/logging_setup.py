"""Logging configuration shared by the CLI and the dashboard.

Modules just use ``logging.getLogger(__name__)``; call :func:`configure_logging`
once at program start.
"""
import logging
from pathlib import Path

_configured = False

NOISY_LOGGERS = ("urllib3", "PIL", "matplotlib", "numba", "httpx", "httpcore", "faster_whisper",
                 "h5py", "tensorflow", "ultralytics", "filelock", "fsspec", "huggingface_hub")


class EmojiFilter(logging.Filter):
    """Replaces emoji with ASCII tags so Windows consoles (cp1252) don't choke."""
    EMOJI_MAP = {
        "✅": "[OK]", "❌": "[FAIL]", "⚠️": "[WARN]", "⚠": "[WARN]", "✂️": "[CUT]", "✂": "[CUT]",
        "🎬": "[VIDEO]", "📊": "[STATS]", "🔥": "", "🚀": "", "📝": "", "⏳": "[WAIT]",
    }

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            for emoji, text in self.EMOJI_MAP.items():
                msg = msg.replace(emoji, text)
            record.msg, record.args = msg, ()
        except Exception:
            pass
        return True


def configure_logging(log_file: Path | None = Path("viral_detector.log"), level: int = logging.INFO) -> None:
    """Idempotent. Console at `level`, full DEBUG log in `log_file`."""
    global _configured
    if _configured:
        return
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(logging.Formatter("%(levelname)-7s %(name)s: %(message)s"))
    console.addFilter(EmojiFilter())
    root.addHandler(console)

    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        root.addHandler(fh)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    _configured = True
