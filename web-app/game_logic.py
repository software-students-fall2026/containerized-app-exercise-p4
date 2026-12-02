"""Game logic for expression challenges."""

import random


def choose_target(labels):
    """Choose a target expression from the supplied labels."""

    return random.choice(labels)


def is_match(target, detected):
    """Return whether the detected expression matches the target."""

    return target == detected
