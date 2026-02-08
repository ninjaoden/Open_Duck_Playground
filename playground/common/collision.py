import jax
import jax.numpy as jp
from mujoco import mjx


def geoms_colliding(data: mjx.Data, geom1: int, geom2: int) -> jax.Array:
    """Return whether two geoms are currently in contact."""
    contact = data.contact
    pair_match = ((contact.geom1 == geom1) & (contact.geom2 == geom2)) | (
        (contact.geom1 == geom2) & (contact.geom2 == geom1)
    )
    # In mjx, valid penetration contacts have negative distance.
    return jp.any(pair_match & (contact.dist < 0))
