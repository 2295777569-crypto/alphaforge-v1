"""Shared simulation / research costs, in CNY."""

COMM_RATE, COMM_MIN = 2.5e-4, 5.0
STAMP_RATE = 5e-4


def fee_of(amount, side):
    commission = max(amount * COMM_RATE, COMM_MIN)
    return round(commission + (amount * STAMP_RATE if side == "sell" else 0.0), 2)
