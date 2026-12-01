"""Image-space two-point lane tracking using the shared motor controller."""

import math

if __package__:
    from .control import SteeringController
else:
    from control import SteeringController


DUAL_DEFAULTS = {"far_fraction": 0.60, "heading_weight": 0.50, "filter_tau": 0.12}


class DualLookaheadController(SteeringController):
    """Use the near offset plus a correction from the two lane centers."""

    def __init__(self, near_fraction, **settings):
        super().__init__(**settings)
        self.near_fraction = near_fraction
        self.heading_weight = DUAL_DEFAULTS["heading_weight"]
        self.filter_tau = DUAL_DEFAULTS["filter_tau"]

    def update_lane(self, near_x, far_x, now):
        """Accept normalized centers, falling back to the near point if needed."""
        if near_x is None:
            return self._halt("no lane")
        return self.update((near_x, near_x if far_x is None else far_x), now)

    def raw_angle(self, near_x, far_x):
        effective_x = near_x + self.heading_weight * (far_x - near_x)
        return super().raw_angle(effective_x, 2.0 * self.near_fraction - 1.0)

    def filter_alpha(self, dt):
        if self.filter_tau <= 0.0:
            return 1.0
        return -math.expm1(-dt / self.filter_tau)
