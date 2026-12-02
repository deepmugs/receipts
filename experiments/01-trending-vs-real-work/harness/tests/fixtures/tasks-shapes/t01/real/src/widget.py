"""Fixture helper used by the shapes fixture build task t01, as it was accepted."""


def total(values):
    """Return the sum of values, or 0 for an empty list."""
    result = 0
    for value in values:
        result += value
    return result
