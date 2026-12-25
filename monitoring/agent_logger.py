
import logging
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "agentweather.log"


def get_agent_logger(agent_name):
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"AgentWeather.{agent_name}")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        file_handler = logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger


def log_agent_event(agent_name, event, level="info"):
    logger = get_agent_logger(agent_name)

    message = f"{event}"

    if level.lower() == "error":
        logger.error(message)
    elif level.lower() == "warning":
        logger.warning(message)
    else:
        logger.info(message)


if __name__ == "__main__":
    test_logger = get_agent_logger("LoggingTest")

    test_logger.info("Agent logging system initialized.")
    test_logger.warning("This is a test warning.")
    test_logger.error("This is a test error.")

    print(f"\nLog file created at: {LOG_FILE}")
