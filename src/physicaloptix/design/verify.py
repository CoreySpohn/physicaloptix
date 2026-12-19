"""Independent judgment of a frozen prescription on a sampling ladder.

``verify`` never reuses a solve: it redraws the prescription at each plan of
a ladder and measures it again. The spread of those measurements is the
numerical error of the value, and a requirement is called met only when the
value plus that error is under its limit and the error is inside the
requirement's declared allowance. A limit is never called met at a depth the
ladder does not resolve.
"""

import dataclasses
import itertools

import numpy as np
from hwoutils.provenance import stamp_tree

from physicaloptix.design.measure import LEGACY_RULE, evaluate
from physicaloptix.design.prescription import SamplingPlan
from physicaloptix.design.problem import LeakageCap, Problem, ThroughputFloor
from physicaloptix.design.record import RequirementVerdict, VerifyRecord

MIN_REFINEMENT_PLANS = 3
# A ladder is converging when the ratio r of its last difference to the one
# before is at most this. The remaining error of a geometric sequence is the
# last difference times r / (1 - r); first-order convergence has r = 1 / 2.
MAX_CONTRACTION = 0.75


@dataclasses.dataclass(frozen=True)
class Ladder:
    """The plans a prescription is replayed on.

    Attributes:
        refinement: Plans in order of increasing resolution.
        variants: Plans that should agree with the finest refinement plan in
            the continuum: shifted, re-sampled or finer in one plane.
    """

    refinement: tuple[SamplingPlan, ...]
    variants: tuple[SamplingPlan, ...] = ()

    @classmethod
    def doubling(cls, base, levels=3, *, parity=True):
        """Pupil and mask sampling doubling from a base plan, with variants.

        The variants of the finest plan are a half-pixel pupil offset (with
        one guard pixel so the raster still holds the aperture), a doubled
        mask sampling, a halved image pitch over the same field and,
        with ``parity``, one more image pixel per side at the same pitch.

        Args:
            base: The coarsest plan.
            levels: Number of refinement plans.
            parity: Include the opposite-parity image grid. Leave it out when
                a region is a cut that exists only on the base parity.

        Returns:
            The ladder.
        """
        refinement = tuple(
            dataclasses.replace(
                base,
                n_pupil=base.n_pupil * 2**k,
                mask_samples_per_lod=base.mask_samples_per_lod * 2**k,
            )
            for k in range(levels)
        )
        fine = refinement[-1]
        odd = fine.n_image % 2
        variants = [
            dataclasses.replace(fine, pupil_offset_px=(0.5, 0.5), pupil_guard_px=1),
            dataclasses.replace(
                fine, mask_samples_per_lod=2 * fine.mask_samples_per_lod
            ),
            dataclasses.replace(
                fine,
                n_image=2 * fine.n_image - odd,
                image_step_lod=fine.image_step_lod / 2,
            ),
        ]
        if parity:
            variants.append(dataclasses.replace(fine, n_image=fine.n_image + 1))
        return cls(refinement, tuple(variants))


def _judge(requirement, values, variant_values, finer_image, bracket):
    floor = isinstance(requirement, ThroughputFloor)
    limit, allowance = requirement.limit, requirement.allowance
    measurable = all(v is not None and np.isfinite(v) for v in values + variant_values)
    differences = ()
    if measurable:
        differences = tuple(float(abs(b - a)) for a, b in itertools.pairwise(values))
    common = {
        "requirement": requirement.name,
        "limit": limit,
        "allowance": allowance,
        "refinement_values": values,
        "bracket": bracket,
    }

    value = error = converging = None
    variant_differences = ()
    if measurable and values:
        value = values[-1]
        variant_differences = tuple(float(abs(v - value)) for v in variant_values)
    if measurable and len(values) >= MIN_REFINEMENT_PLANS:
        last, previous = differences[-1], differences[-2]
        ratio = last / previous if previous > 0 else float(last > 0)
        converging = bool(ratio <= MAX_CONTRACTION)
        tail = last * max(1.0, ratio / (1 - ratio)) if converging else last
        error = float(max((tail, *variant_differences)))
    common |= {
        "value": value,
        "error": error,
        "converging": converging,
        "refinement_differences": differences,
        "variant_differences": variant_differences,
    }
    beyond = error is None or not converging or error > allowance

    if bracket is not None:
        low, high = bracket.lower, bracket.upper
        met = low >= limit if floor else high <= limit
        violated = high < limit if floor else low > limit
        status = "pass" if met else "fail" if violated else "unresolved"
        reason = (
            f"closed-form bracket [{low:.6e}, {high:.6e}] on the continuous "
            f"maximum: {bracket.basis}"
        )
        # A maximum over pixel centers cannot exceed the continuous maximum.
        replays = [v for v in values + variant_values if v is not None]
        if any(not v <= high for v in replays):
            status = "unresolved"
            reason = f"a replayed value exceeds the bracket upper end {high:.6e}"
        return RequirementVerdict(
            status=status,
            evidence="guaranteed",
            reason=reason,
            beyond_accuracy=beyond,
            **common,
        )
    if not measurable:
        return RequirementVerdict(
            status="unknown",
            evidence="none",
            reason="not measurable on every plan of the ladder",
            beyond_accuracy=True,
            **common,
        )
    if len(values) < MIN_REFINEMENT_PLANS:
        return RequirementVerdict(
            status="unknown",
            evidence="none",
            reason=f"fewer than {MIN_REFINEMENT_PLANS} refinement plans",
            beyond_accuracy=True,
            **common,
        )

    margin = (value - limit) if floor else (limit - value)
    needs_finer = (
        isinstance(requirement, LeakageCap)
        and requirement.statistic == "max"
        and not finer_image
    )
    sampled_peak = (
        isinstance(requirement, LeakageCap) and requirement.statistic == "max"
    )
    if not converging:
        status, reason = "unresolved", "ladder not converging"
    elif sampled_peak and max(variant_values, default=value) - differences[-1] > limit:
        # Every replay samples the same continuous maximum from below.
        status, reason = "fail", "a variant replay exceeds the limit"
    elif margin < -error:
        status, reason = "fail", "violation exceeds the measured numerical error"
    elif margin < error:
        status, reason = "unresolved", "limit within the measured numerical error"
    elif error > allowance:
        status, reason = "unresolved", "numerical error exceeds the allowance"
    elif needs_finer:
        status, reason = "unresolved", "maximum not replayed at a finer image pitch"
    else:
        status, reason = "pass", "value plus numerical error within the limit"
    return RequirementVerdict(
        status=status,
        evidence="replayed",
        reason=reason,
        beyond_accuracy=beyond,
        **common,
    )


def verify(prescription, problem, ladder, *, fit_record=None, brackets=()):
    """Judge every requirement of a problem for a frozen prescription.

    Args:
        prescription: The design, replayed as given.
        problem: The requirements.
        ladder: Refinement plans and variants of the finest.
        fit_record: Optional record of the solve that produced the design;
            the caps of the problem it fitted are replayed at the solve plan
            and reported.
        brackets: Closed-form brackets on the continuous maximum of leakage
            over the region of a maximum cap. A bracket decides its
            requirement with ``"guaranteed"`` evidence.

    Returns:
        The verification record with one verdict per requirement.

    Raises:
        hwoutils.PrecisionError: Not running in float64.
        ValueError: A bracket or the fit record belongs to another design.
    """
    digest = prescription.digest()
    by_name = {}
    requirements = {r.name: r for r in problem.requirements}
    for bracket in brackets:
        target = requirements.get(bracket.requirement)
        if (
            bracket.prescription_digest != digest
            or not isinstance(target, LeakageCap)
            or target.statistic != "max"
            or target.region != bracket.region
            or bracket.requirement in by_name
        ):
            raise ValueError(
                f"bracket for {bracket.requirement!r} does not belong to this "
                "prescription and a maximum cap on the same region"
            )
        if not bracket.lower <= bracket.upper:
            raise ValueError("bracket lower end exceeds its upper end")
        by_name[bracket.requirement] = bracket

    refinement = tuple(evaluate(prescription, problem, p) for p in ladder.refinement)
    variants = tuple(evaluate(prescription, problem, p) for p in ladder.variants)
    finest = ladder.refinement[-1] if ladder.refinement else None
    finer_image = finest is not None and any(
        np.isclose(p.image_step_lod, finest.image_step_lod / 2, rtol=1e-3, atol=0.0)
        or p.image_step_lod < finest.image_step_lod / 2
        for p in ladder.variants
    )
    verdicts = tuple(
        _judge(
            requirement,
            tuple(m.values[requirement.name] for m in refinement),
            tuple(m.values[requirement.name] for m in variants),
            finer_image,
            by_name.get(requirement.name),
        )
        for requirement in problem.requirements
    )

    fit_replay = None
    if fit_record is not None:
        if fit_record.solved_digest != digest:
            raise ValueError("the fit record belongs to another prescription")
        peaks = Problem(
            tuple(
                dataclasses.replace(r, statistic="max")
                for r in fit_record.problem.requirements
                if r.name in fit_record.forward_peak
            )
        )
        replayed = evaluate(prescription, peaks, fit_record.plan)
        fit_replay = {
            name: (recorded, replayed.values[name])
            for name, recorded in fit_record.forward_peak.items()
        }

    return VerifyRecord(
        prescription_digest=digest,
        problem_digest=stamp_tree(dataclasses.astuple(problem), label="problem"),
        rule=LEGACY_RULE,
        refinement=refinement,
        variants=variants,
        verdicts=verdicts,
        fit_replay=fit_replay,
    )
