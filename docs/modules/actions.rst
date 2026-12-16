********************************
Actions and orbits (``actions``)
********************************

In ``actions`` you'll find functions for calculating the actions of each star in a ``cogsworth``
:class:`~cogsworth.pop.Population`, both at birth and at present day. This can be done with either ``galpy``
(:func:`~cogsworth.actions.compute_galpy_actions`) or ``agama``
(:func:`~cogsworth.actions.compute_agama_actions`). There are also some helper functions for converting
coordinates, analyzing orbits and plotting.

.. automodapi:: cogsworth.actions
    :no-heading:
