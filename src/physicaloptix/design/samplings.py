"""One score of a design on several drawings of it.

A drawing turns the edges of a pupil into a staircase, and the staircase scatters light
into a deep null. An optimizer that works on one drawing cancels that light too, and
what it gains there is lost on every other drawing. The score and its derivative are
right for the drawing, so nothing in them shows it. Only another drawing does.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from physicaloptix.design.prescription import (
    MASK_AXIS,
    Drawn,
    Prescription,
    SamplingPlan,
)


def score_at_samplings(
    prescription: Prescription,
    plans: Sequence[SamplingPlan],
    score: Callable[[Drawn], PyTree],
) -> PyTree:
    """Draw a design on each sampling plan and score every drawing.

    Take the plan that an optimizer used and at least two finer ones, and score the
    design from before and after the optimization. A gain is real if it is still there
    on the finer plans and the scores there have stopped changing::

        plans = [SamplingPlan(64, 8), SamplingPlan(97, 12), SamplingPlan(145, 18)]
        before = score_at_samplings(start, plans, leakage)
        after = score_at_samplings(optimized, plans, leakage)

    Equal scores say something only if the drawings really differ:

    - Refine the samples of an occulter together with those of the pupil.
    - Use numbers of pupil samples without a common factor. An edge that lies between
      two pixels at 32 samples does so at 64 and 128 too.
    - Let the finest plan have several samples across
      ``prescription.feature_scale_diam()``, or no plan sees the finest pattern of the
      apodizer.
    - Offsets of opposite sign draw mirror images of a symmetric design, with the same
      scores. This is not refused.

    Args:
        prescription: The design.
        plans: Sampling plans, each of which draws other optics than the rest.
        score: Function of the drawn optics that returns numbers whose shapes do not
            depend on the sampling, such as a leakage or an exposure time. Anything
            sampled on the pupil, such as the modes of a drift, has to be made in it,
            on ``drawn.entrance.grid``. The coefficients of ``zernike_basis``,
            ``fourier_dm_basis`` and ``segment_ptt_basis`` mean the same on every grid,
            so those of one drawing hold for all. Leave plans with an offset out then:
            they move the optics and not the grid, and a score does not learn how far.

    Returns:
        What ``score`` returns, with a new first axis in the order of ``plans``. It can
        be differentiated in the coefficients of the design.

    Raises:
        ValueError: There are fewer than two plans, or two of them draw the same
            optics. Offsets that differ by whole pixels, and a wider guard alone, do.
    """
    plans = tuple(plans)
    if len(plans) < 2:
        raise ValueError("one drawing cannot show what depends on the drawing")
    reads_mask_sampling = MASK_AXIS in prescription.numerical_axes()
    seen = {}
    for plan in plans:
        # A shift by whole pixels moves the same drawing, and a guard adds only zeros.
        drawing = plan.n_pupil, *(round(px % 1, 9) % 1 for px in plan.pupil_offset_px)
        if reads_mask_sampling:
            drawing += (round(plan.mask_samples_per_lod, 9),)
        if drawing in seen:
            raise ValueError(
                f"{seen[drawing]} and {plan} draw the same optics, so equal scores "
                "would say nothing"
            )
        seen[drawing] = plan
    scores = [score(prescription.draw(plan)) for plan in plans]
    return jax.tree.map(lambda *each: jnp.stack(each), *scores)
