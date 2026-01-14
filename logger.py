"""
Logging utility for the image classification pipeline.
Handles both file logging and console output.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


class DualLogger:
    """
    Logger that writes to both console and file simultaneously.
    """

    def __init__(self, log_dir: str = "logs", log_name: str = None):
        """
        Initialize the dual logger.

        Args:
            log_dir: Directory to save log files
            log_name: Name for the log file (auto-generated if None)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Generate log filename with timestamp
        if log_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_name = f"pipeline_{timestamp}.log"

        self.log_file = self.log_dir / log_name

        # Setup logger
        self.logger = logging.getLogger("ImageClassificationPipeline")
        self.logger.setLevel(logging.INFO)

        # Clear existing handlers
        self.logger.handlers.clear()

        # File handler
        file_handler = logging.FileHandler(self.log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)

        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        self.info(f"Logging initialized. Log file: {self.log_file}")

    def info(self, message):
        """Log info level message."""
        self.logger.info(message)

    def warning(self, message):
        """Log warning level message."""
        self.logger.warning(message)

    def error(self, message):
        """Log error level message."""
        self.logger.error(message)

    def debug(self, message):
        """Log debug level message."""
        self.logger.debug(message)

    def print(self, message):
        """Alias for info - prints to both console and file."""
        self.info(message)

    def close(self):
        """Close all handlers."""
        for handler in self.logger.handlers:
            handler.close()
            self.logger.removeHandler(handler)


class TeeOutput:
    """
    Redirect print statements to both console and file.
    """

    def __init__(self, log_file):
        """
        Initialize the tee output.

        Args:
            log_file: Path to the log file
        """
        self.terminal = sys.stdout
        self.log = open(log_file, 'a', encoding='utf-8')

    def write(self, message):
        """Write to both terminal and log file."""
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        """Flush both outputs."""
        self.terminal.flush()
        self.log.flush()

    def close(self):
        """Close the log file."""
        self.log.close()


def setup_logging(log_dir: str = "logs", log_name: str = None):
    """
    Setup logging to redirect all print statements to both console and file.

    Args:
        log_dir: Directory to save log files
        log_name: Name for the log file (auto-generated if None)

    Returns:
        Path to the log file
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Generate log filename with timestamp
    if log_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_name = f"pipeline_{timestamp}.log"

    log_file = log_dir / log_name

    # Redirect stdout to both console and file
    sys.stdout = TeeOutput(log_file)

    print(f"=" * 70)
    print(f"LOG FILE: {log_file}")
    print(f"=" * 70)

    return log_file
