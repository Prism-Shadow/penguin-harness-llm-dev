"""The spend guard: reserve a request's worst case before sending it, settle at the real cost."""

from __future__ import annotations


class Budget:
    def __init__(self, limit_cny: float, spent_cny: float = 0.0) -> None:
        self.limit = limit_cny
        self.spent = spent_cny
        self.reserved = 0.0

    def try_reserve(self, worst_case_cny: float) -> bool:
        """Reserve the worst case of the next request; False when it could cross the limit."""
        if self.spent + self.reserved + worst_case_cny > self.limit + 1e-12:
            return False
        self.reserved += worst_case_cny
        return True

    def settle(self, reserved_cny: float, actual_cny: float) -> None:
        self.reserved = max(0.0, self.reserved - reserved_cny)
        self.spent += actual_cny

    def release(self, reserved_cny: float) -> None:
        self.reserved = max(0.0, self.reserved - reserved_cny)
