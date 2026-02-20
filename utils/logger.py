import logging
import os
from datetime import datetime


class LoggerFactory:

    @staticmethod
    def create_logger(name: str) -> logging.Logger:

        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)

        if logger.handlers:
            return logger  # evita duplicar handlers

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        if not os.path.exists("logs"):
            os.makedirs("logs")

        filename = f"logs/eda_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        file_handler = logging.FileHandler(filename)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger
