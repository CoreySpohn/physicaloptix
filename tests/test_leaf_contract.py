"""Chain construction stores its aberration map as a strong leaf."""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import canonical
from test_ifs import make_chain


def test_stop_opd_map_takes_the_working_precision():
    """A float32 NumPy map is widened to the working precision, strongly typed."""
    shape = make_chain().stop_grid.shape
    chain = make_chain(stop_opd_nm=np.zeros(shape, dtype=np.float32))
    assert chain.stop_opd_nm.dtype == canonical(jnp.ones(())).dtype
    assert not chain.stop_opd_nm.weak_type
