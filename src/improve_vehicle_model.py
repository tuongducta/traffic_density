"""Baseline train -> two hard-negative rounds -> final train."""

import argparse
import logging

from src.config import HARD_NEGATIVE_MAX_FRAMES, HARD_NEGATIVE_ROUNDS
from src.hard_negative_mining import mine
from src.logger import setup_logger
from src.train_svm import train

logger = logging.getLogger(__name__)


def improve(location: str, rounds: int, max_frames: int):
    setup_logger("improve_vehicle_model", location)
    train(location)
    for round_index in range(rounds):
        logger.info("Hard-negative mining vòng %d/%d", round_index + 1, rounds)
        added = mine(location, max_frames)
        if added == 0:
            logger.info("Không còn hard-negative mới; dừng sớm.")
            break
        train(location)


def main():
    parser = argparse.ArgumentParser(description="Train HOG-SVM với hard-negative mining.")
    parser.add_argument("--location", default="DiaChi1")
    parser.add_argument("--rounds", type=int, default=HARD_NEGATIVE_ROUNDS)
    parser.add_argument("--max-frames", type=int, default=HARD_NEGATIVE_MAX_FRAMES)
    args = parser.parse_args()
    improve(args.location, args.rounds, args.max_frames)


if __name__ == "__main__":
    main()
