"""Configurable game conventions. Verify these against the platform's rules."""

# Inferred from the screenshots supplied in the conversation; not independently
# verified. The app preserves published fields and flags disagreements rather
# than silently changing the source data.
BIG_SMALL_BY_NUMBER = {
    0: "Small", 1: "Small", 2: "Small", 3: "Small", 4: "Small",
    5: "Big", 6: "Big", 7: "Big", 8: "Big", 9: "Big",
}

COLOURS_BY_NUMBER = {
    0: ["red", "violet"],
    1: ["green"],
    2: ["red"],
    3: ["green"],
    4: ["red"],
    5: ["green", "violet"],
    6: ["red"],
    7: ["green"],
    8: ["red"],
    9: ["green"],
}

# This is an assumption used only for the illustrative goodness-of-fit test.
# Change it only when the platform's documented rules support a different null.
UNIFORM_NUMBER_NULL = {digit: 0.1 for digit in range(10)}
