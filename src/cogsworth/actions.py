import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import CartesianRepresentation, SkyCoord
import gala.dynamics as gd
from gala.units import galactic

from cogsworth.utils import check_dependencies, translate_COSMIC_tables

__all__ = ["surface_of_section_cylindrical", "surface_of_section_cartesian",
           "ps_to_xv_cartesian", "ps_to_xv_cylindrical", "last_points", "galpy_actions_parallel",
           "compute_galpy_actions", "compute_agama_actions", "action_diamond_outline"]

# default units of (x, y, z, vx, vy, vz) and (R, vR, vT, z, vz, phi), the latter in the order galpy expects
CARTESIAN_UNITS = [u.kpc, u.kpc, u.kpc, u.km / u.s, u.km / u.s, u.km / u.s]
CYLINDRICAL_UNITS = [u.kpc, u.km / u.s, u.km / u.s, u.kpc, u.km / u.s, u.rad]

# scales that galpy uses to convert to its internal units
GALPY_RO, GALPY_VO = 8.0 * u.kpc, 220.0 * u.km / u.s

# thread limit of a galpy worker process, stored so that it lasts as long as the process
_thread_limit = None



def _interpolate_crossings(normal, v_normal, *values):
    """Linearly interpolate values to the times at which an orbit crosses a plane in the positive direction

    Parameters
    ----------
    normal : :class:`~numpy.ndarray`
        Coordinate normal to the plane at each timestep (the plane is at 0)
    v_normal : :class:`~numpy.ndarray`
        Velocity normal to the plane at each timestep
    *values : :class:`~numpy.ndarray`
        Values to interpolate, given at each timestep

    Returns
    -------
    sections : `list` of :class:`~numpy.ndarray`
        Each of the values at each crossing
    """
    i = np.where((normal[:-1] < 0) & (normal[1:] >= 0) & (v_normal[1:] > 0))[0]
    frac = -normal[i] / (normal[i + 1] - normal[i])
    return [value[i] + frac * (value[i + 1] - value[i]) for value in values]


def surface_of_section_cylindrical(orbit):
    """Compute the surface of section of an orbit in the :math:`(R, v_R)` plane

    The section is taken each time that the orbit crosses the Galactic plane (:math:`z = 0`) moving upwards
    (:math:`v_z > 0`), linearly interpolating between the timesteps on either side of the crossing.

    Parameters
    ----------
    orbit : :class:`~gala.dynamics.Orbit`
        Orbit of a single object

    Returns
    -------
    r_section : :class:`~numpy.ndarray`
        Cylindrical radius at each crossing, in the units of the orbit
    vr_section : :class:`~numpy.ndarray`
        Radial velocity at each crossing, in the units of the orbit
    t_section : :class:`~numpy.ndarray`
        Time of each crossing, in the units of the orbit
    """
    cyl = orbit.cylindrical
    r_section, vr_section, t_section = _interpolate_crossings(cyl.pos.z.value, cyl.vel.d_z.value,
                                                              cyl.pos.rho.value, cyl.vel.d_rho.value,
                                                              cyl.t.value)
    return r_section, vr_section, t_section


def surface_of_section_cartesian(orbit, plane="y=0"):
    """Compute the surface of section of an orbit in the :math:`(x, v_x)` plane

    The section is taken each time that the orbit crosses the chosen plane moving in the positive direction,
    linearly interpolating between the timesteps on either side of the crossing.

    Parameters
    ----------
    orbit : :class:`~gala.dynamics.Orbit`
        Orbit of a single object
    plane : `str`, optional
        Plane in which to take the section, either "y=0" or "z=0", by default "y=0"

    Returns
    -------
    x_section : :class:`~numpy.ndarray`
        :math:`x` position at each crossing, in the units of the orbit
    vx_section : :class:`~numpy.ndarray`
        :math:`x` velocity at each crossing, in the units of the orbit
    t_section : :class:`~numpy.ndarray`
        Time of each crossing, in the units of the orbit

    Raises
    ------
    ValueError
        If ``plane`` is not "y=0" or "z=0"
    """
    cart = orbit.cartesian
    if plane == "y=0":
        normal, v_normal = cart.pos.y.value, cart.vel.d_y.value
    elif plane == "z=0":
        normal, v_normal = cart.pos.z.value, cart.vel.d_z.value
    else:
        raise ValueError("Unsupported plane. Use 'y=0' or 'z=0'.")

    x_section, vx_section, t_section = _interpolate_crossings(normal, v_normal, cart.pos.x.value,
                                                              cart.vel.d_x.value, cart.t.value)
    return x_section, vx_section, t_section


def _get_representations(phase_space, representation):
    """Convert phase space positions to positions and velocities in a given representation

    Parameters
    ----------
    phase_space : :class:`~gala.dynamics.PhaseSpacePosition`, :class:`~astropy.coordinates.SkyCoord` or `list`
        Positions and velocities, see :func:`ps_to_xv_cartesian`
    representation : `str`
        Name of the representation, either "cartesian" or "cylindrical"

    Returns
    -------
    reps : `list` of `tuple`
        Position (:class:`~astropy.coordinates.BaseRepresentation`) and velocity
        (:class:`~astropy.coordinates.BaseDifferential`) of each item in ``phase_space``

    Raises
    ------
    TypeError
        If ``phase_space`` is not one of the types listed above
    """
    if isinstance(phase_space, SkyCoord):
        rep = phase_space.represent_as(representation)
        return [(rep, rep.differentials["s"])]

    # a single object may hold many stars, treat it in the same way as a list of one object
    if isinstance(phase_space, gd.PhaseSpacePosition):
        phase_space = [phase_space]

    if not all(isinstance(ps, gd.PhaseSpacePosition) for ps in phase_space):
        raise TypeError("`phase_space` must be a gala PhaseSpacePosition or Orbit, a list of these, or an "
                        f"astropy SkyCoord, not {type(phase_space)}")

    reps = [ps.represent_as(representation) for ps in phase_space]
    return [(rep.pos, rep.vel) for rep in reps]


def _flatten_quantity(values, unit):
    """Convert a list of :class:`~astropy.units.Quantity` to one flat array with the given unit"""
    return np.concatenate([np.ravel(value.to_value(unit)) for value in values]) * unit


def ps_to_xv_cartesian(phase_space, units=False, unit_array=None):
    """Convert phase space positions to arrays of Cartesian positions and velocities

    .. note::

        A :class:`~astropy.coordinates.SkyCoord` is not transformed to another frame, so transform it to a
        Galactocentric frame first if you need Galactocentric coordinates.

    Parameters
    ----------
    phase_space : :class:`~gala.dynamics.PhaseSpacePosition`, :class:`~astropy.coordinates.SkyCoord` or `list`
        Positions and velocities, either as a single :class:`~gala.dynamics.PhaseSpacePosition` or
        :class:`~gala.dynamics.Orbit`, a list of them, or a :class:`~astropy.coordinates.SkyCoord`
    units : `bool`, optional
        Whether to return the coordinates with units, by default False
    unit_array : `list` of :class:`~astropy.units.Unit`, optional
        Units of each of the six coordinates, by default kpc for positions and km/s for velocities

    Returns
    -------
    xv : :class:`~numpy.ndarray`, shape (6, N), or `list` of :class:`~astropy.units.Quantity`
        Coordinates :math:`(x, y, z, v_x, v_y, v_z)`, as a list of one array per coordinate if
        ``units=True``. If ``phase_space`` is None then this is a list of six NaNs.

    Raises
    ------
    TypeError
        If ``phase_space`` is not one of the types listed above
    """
    if phase_space is None:
        return [np.nan] * 6

    unit_array = CARTESIAN_UNITS if unit_array is None else unit_array
    pos, vel = zip(*_get_representations(phase_space, "cartesian"))

    xv = [_flatten_quantity(values, unit) for values, unit in zip([
        [p.x for p in pos], [p.y for p in pos], [p.z for p in pos],
        [v.d_x for v in vel], [v.d_y for v in vel], [v.d_z for v in vel]
    ], unit_array)]
    return xv if units else np.array([q.value for q in xv])


def ps_to_xv_cylindrical(phase_space, units=False, unit_array=None, vT_sun=0 * u.km / u.s):
    """Convert phase space positions to arrays of cylindrical positions and velocities

    The coordinates are in the order that ``galpy`` expects when creating a :class:`galpy.orbit.Orbit`.

    .. note::

        A :class:`~astropy.coordinates.SkyCoord` is not transformed to another frame, so transform it to a
        Galactocentric frame first if you need Galactocentric coordinates.

    Parameters
    ----------
    phase_space : :class:`~gala.dynamics.PhaseSpacePosition`, :class:`~astropy.coordinates.SkyCoord` or `list`
        Positions and velocities, either as a single :class:`~gala.dynamics.PhaseSpacePosition` or
        :class:`~gala.dynamics.Orbit`, a list of them, or a :class:`~astropy.coordinates.SkyCoord`
    units : `bool`, optional
        Whether to return the coordinates with units, by default False
    unit_array : `list` of :class:`~astropy.units.Unit`, optional
        Units of each of the six coordinates, by default kpc for :math:`R` and :math:`z`, km/s for velocities
        and radians for :math:`\\phi`
    vT_sun : :class:`~astropy.units.Quantity` [velocity], optional
        Velocity to add to the tangential velocities, such as that of the Sun if the input velocities are
        relative to it, by default 0 km/s

    Returns
    -------
    xv : :class:`~numpy.ndarray`, shape (6, N), or `list` of :class:`~astropy.units.Quantity`
        Coordinates :math:`(R, v_R, v_T, z, v_z, \\phi)`, as a list of one array per coordinate if
        ``units=True``. If ``phase_space`` is None then this is a list of six NaNs.

    Raises
    ------
    TypeError
        If ``phase_space`` is not one of the types listed above
    """
    if phase_space is None:
        return [np.nan] * 6

    unit_array = CYLINDRICAL_UNITS if unit_array is None else unit_array
    pos, vel = zip(*_get_representations(phase_space, "cylindrical"))

    xv = [_flatten_quantity(values, unit) for values, unit in zip([
        [p.rho for p in pos], [v.d_rho for v in vel], [p.rho * v.d_phi / u.rad for p, v in zip(pos, vel)],
        [p.z for p in pos], [v.d_z for v in vel], [p.phi for p in pos]
    ], unit_array)]
    xv[2] += vT_sun
    return xv if units else np.array([q.value for q in xv])


def last_points(orbits):
    """Get the final position and velocity of each orbit as a single vectorized object

    Converting one array-valued object to other coordinates is ~100x faster than converting ``orbit[-1]`` for
    one orbit at a time.

    Parameters
    ----------
    orbits : `list` of :class:`~gala.dynamics.Orbit`
        Orbits, for example :attr:`~cogsworth.pop.Population.primary_orbits`

    Returns
    -------
    final_points : :class:`~gala.dynamics.PhaseSpacePosition`, shape (len(orbits),)
        Final position (in kpc) and velocity (in km/s) of each orbit
    """
    pos = np.empty((3, len(orbits)))
    vel = np.empty((3, len(orbits)))
    for i, orbit in enumerate(orbits):
        cart = orbit if isinstance(orbit.pos, CartesianRepresentation) else orbit.cartesian
        pos[:, i] = cart.pos.xyz.to_value(u.kpc).reshape(3, -1)[:, -1]
        vel[:, i] = cart.vel.d_xyz.to_value(u.km / u.s).reshape(3, -1)[:, -1]
    return gd.PhaseSpacePosition(pos=pos * u.kpc, vel=vel * u.km / u.s)


def _get_states(pop):
    """Get the initial and present-day state of each star in a population

    Parameters
    ----------
    pop : :class:`~cogsworth.pop.Population`
        Population for which galactic evolution has been performed

    Returns
    -------
    states : `dict` of :class:`~gala.dynamics.PhaseSpacePosition`
        State of each binary at birth ("init") and of each primary ("final1") and secondary ("final2") at
        present day

    Raises
    ------
    ValueError
        If the population has no initial phase space, or it doesn't match the binaries in the population
    """
    if pop.initial_phase_space is None:
        raise ValueError("Population has no initial phase space. Run `perform_galactic_evolution` first, or "
                         "include 'initial_galaxy' in `parts` if you loaded this population from a file.")
    if len(pop.initial_phase_space.x) != len(pop):
        raise ValueError(f"Population has {len(pop)} binaries but its initial phase space has "
                         f"{len(pop.initial_phase_space.x)} entries, so the two can't be matched.")

    return {"init": pop.initial_phase_space,
            "final1": last_points(pop.primary_orbits),
            "final2": last_points(pop.secondary_orbits)}


def _single_threaded_worker():      # pragma: no cover
    """Limit a worker process to a single OpenMP thread

    ``galpy``'s Staeckel solver uses every thread by default and, with more than one, it puts its NaNs on
    different stars from run to run (finite values are unaffected).
    """
    from threadpoolctl import threadpool_limits
    global _thread_limit
    _thread_limit = threadpool_limits(limits=1)


def _galpy_actions_chunk(args):
    """Calculate the actions of one chunk of stars, see :func:`galpy_actions_parallel`

    Parameters
    ----------
    args : `tuple`
        Cylindrical coordinates of the stars in the chunk and the galactic potential

    Returns
    -------
    jr, lz, jz : :class:`~numpy.ndarray`
        Actions of each star
    """
    from galpy.orbit import Orbit
    from galpy.actionAngle import estimateDeltaStaeckel

    cyl, potential = args
    orbit = Orbit([c * unit for c, unit in zip(cyl, CYLINDRICAL_UNITS)], ro=GALPY_RO, vo=GALPY_VO)

    # use the same potential as the orbit integration, the Staeckel delta is estimated for each star
    galpy_pot = potential.as_interop("galpy", ro=GALPY_RO, vo=GALPY_VO)
    action_args = {"pot": galpy_pot, "type": "staeckel", "c": True}
    jr = np.atleast_1d(orbit.jr(**action_args))
    lz = np.atleast_1d(orbit.Lz())
    jz = np.atleast_1d(orbit.jz(**action_args))

    # where galpy's automatic delta estimate is NaN (outer disk, far halo), galpy returns NaN or, depending
    # on which other stars share the call and on the thread count, exactly 0. Make all of those NaN (this is
    # the same delta that galpy's Orbit._setupaA computes), stars with a valid delta are unaffected by either
    R, z = orbit.R(use_physical=False, dontreshape=True), orbit.z(use_physical=False, dontreshape=True)
    offset_z = z + (np.fabs(z) < 1e-8) * (2.0 * (z >= 0) - 1.0) * 1e-10
    no_delta = np.isnan(estimateDeltaStaeckel(galpy_pot, R, offset_z, no_median=True, use_physical=False))
    jr[no_delta] = np.nan
    jz[no_delta] = np.nan
    return jr, lz, jz


def galpy_actions_parallel(cyl, potential, processes):
    """Calculate actions with ``galpy``'s Staeckel approximation, splitting the stars over several processes

    Parameters
    ----------
    cyl : :class:`~numpy.ndarray`, shape (6, N)
        Cylindrical coordinates :math:`(R, v_R, v_T, z, v_z, \\phi)` of each star in kpc, km/s and radians
        (the output of :func:`ps_to_xv_cylindrical` with its default units)
    potential : :class:`Potential <gala.potential.potential.PotentialBase>`
        Galactic potential in which to calculate the actions
    processes : `int`
        Number of worker processes to use, no workers are started if this is 1

    Returns
    -------
    actions : `list` of :class:`~numpy.ndarray`
        Radial action, :math:`J_R`, angular momentum, :math:`L_z = J_\\phi`, and vertical action,
        :math:`J_z`, of each star in kpc km/s. :math:`J_R` and :math:`J_z` are NaN for stars where ``galpy``
        can't estimate the focal length of the Staeckel approximation.
    """
    # this also imports galpy, which must happen before the threads are limited (here or in the workers) since
    # threadpoolctl can only limit libraries that are already loaded
    assert check_dependencies(["galpy", "threadpoolctl"])
    from threadpoolctl import threadpool_limits

    n_chunks = max(1, min(cyl.shape[1], 4 * processes))
    args = [(chunk, potential) for chunk in np.array_split(cyl, n_chunks, axis=1)]
    if processes > 1:
        # use fork so that scripts without a `__main__` guard are not re-run by the workers
        with ProcessPoolExecutor(processes, mp_context=mp.get_context("fork"),
                                 initializer=_single_threaded_worker) as pool:
            parts = list(pool.map(_galpy_actions_chunk, args))
    else:
        # limit the threads here too so that the NaNs are deterministic
        with threadpool_limits(limits=1):
            parts = [_galpy_actions_chunk(a) for a in args]
    return [np.concatenate(p) for p in zip(*parts)]


def compute_galpy_actions(pop, processes=None):
    """Calculate initial and present-day actions, coordinates, energies and angular momenta with ``galpy``

    Actions are calculated with the Staeckel approximation in the galactic potential of the population. See
    :func:`compute_agama_actions` for the same thing with ``agama``.

    Parameters
    ----------
    pop : :class:`~cogsworth.pop.Population`
        Population for which to calculate actions, galactic evolution must already have been performed
    processes : `int`, optional
        Number of processes to use, by default the number used by the population

    Returns
    -------
    galpy_actions : :class:`~pandas.DataFrame`
        Table with one row for each binary, labeled by its ``bin_num``. Every other column has a suffix for
        the state it describes: ``_init`` for the binary at birth, and ``_final1`` and ``_final2`` for the
        primary and secondary at present day (these are identical unless the binary was disrupted). The
        columns are

        - ``Jr``, ``Jphi``, ``Jz``: actions in kpc km/s (``Jr`` and ``Jz`` can be NaN, see
          :func:`galpy_actions_parallel`)
        - ``Jtot``: total action, ``abs(Jphi) + Jr + Jz``, in kpc km/s
        - ``R``, ``vR``, ``vT``, ``z``, ``vz``, ``phi``: cylindrical coordinates in kpc, km/s and radians
        - ``x``, ``y``, ``z``, ``vx``, ``vy``, ``vz``: Cartesian coordinates in kpc and km/s
        - ``vtot``: total speed in km/s
        - ``Lx``, ``Ly``, ``Lz``: angular momentum in kpc km/s
        - ``E``: specific orbital energy in kpc^2 / Myr^2

    Raises
    ------
    ValueError
        If the population has no initial phase space, or it doesn't match the binaries in the population
    """
    processes = pop.processes if processes is None else processes
    states = _get_states(pop)

    cylindrical = {k: ps_to_xv_cylindrical(ps) for k, ps in states.items()}
    cartesian = {k: ps_to_xv_cartesian(ps) for k, ps in states.items()}

    # calculate the actions of all three states at once so that only a single pool is needed
    jr, lz, jz = galpy_actions_parallel(np.hstack(list(cylindrical.values())), pop.galactic_potential,
                                        processes)

    table = {"bin_num": np.asarray(pop.bin_nums)}
    for k, Jr, Jphi, Jz in zip(states, np.split(jr, 3), np.split(lz, 3), np.split(jz, 3)):
        table[f"Jr_{k}"], table[f"Jphi_{k}"], table[f"Jz_{k}"] = Jr, Jphi, Jz
        table[f"Jtot_{k}"] = np.fabs(Jphi) + Jr + Jz

    for k in states:
        for name, values in zip(["R", "vR", "vT", "z", "vz", "phi"], cylindrical[k]):
            table[f"{name}_{k}"] = values
    for k in states:
        for name, values in zip(["x", "y", "z", "vx", "vy", "vz"], cartesian[k]):
            table[f"{name}_{k}"] = values
    for k in states:
        table[f"vtot_{k}"] = np.sqrt(np.sum(cartesian[k][3:]**2, axis=0))

    for k, ps in states.items():
        L = ps.angular_momentum().to_value(u.kpc * u.km / u.s)
        table[f"Lx_{k}"], table[f"Ly_{k}"], table[f"Lz_{k}"] = L
        table[f"E_{k}"] = ps.energy(hamiltonian=pop.galactic_potential).to_value(u.kpc**2 / u.Myr**2)

    return pd.DataFrame(table)


def compute_agama_actions(pop):
    """Calculate initial and present-day actions with ``agama``

    Actions are calculated with the Staeckel fudge in the galactic potential of the population. ``agama`` is
    multithreaded and will use as many threads as the population has processes.

    .. warning::

        These actions are in kpc^2 / Myr, while :func:`compute_galpy_actions` uses kpc km/s

    Parameters
    ----------
    pop : :class:`~cogsworth.pop.Population`
        Population for which to calculate actions, galactic evolution must already have been performed

    Returns
    -------
    agama_actions : :class:`~pandas.DataFrame`
        Table with one row for each binary, labeled by its ``bin_num``. Every other column has a suffix for
        the state it describes: ``_init`` for the binary at birth, and ``_final1`` and ``_final2`` for the
        primary and secondary at present day (these are identical unless the binary was disrupted). The
        columns are

        - ``Jr``, ``Jz``, ``Jphi``: actions in kpc^2 / Myr
        - ``Jtot``: total action, ``abs(Jphi) + Jr + Jz``, in kpc^2 / Myr
        - ``x``, ``y``, ``z``, ``vx``, ``vy``, ``vz``: Cartesian coordinates in kpc and kpc / Myr (only for
          ``_init``)

    Raises
    ------
    ValueError
        If the population has no initial phase space, or it doesn't match the binaries in the population
    """
    assert check_dependencies("agama")
    import agama
    agama.setUnits(**{k: galactic[k] for k in ['length', 'mass', 'time']})
    agama.setNumThreads(pop.processes)

    action_finder = agama.ActionFinder(pop.galactic_potential.as_interop("agama"))
    agama_units = [u.kpc] * 3 + [u.kpc / u.Myr] * 3
    xv = {k: ps_to_xv_cartesian(ps, unit_array=agama_units) for k, ps in _get_states(pop).items()}

    table = {"bin_num": np.asarray(pop.bin_nums)}
    for k in xv:
        Jr, Jz, Jphi = action_finder(xv[k].T).T
        table[f"Jr_{k}"], table[f"Jz_{k}"], table[f"Jphi_{k}"] = Jr, Jz, Jphi
        table[f"Jtot_{k}"] = np.fabs(Jphi) + Jr + Jz
    for name, values in zip(["x", "y", "z", "vx", "vy", "vz"], xv["init"]):
        table[f"{name}_init"] = values

    return pd.DataFrame(table)


def action_diamond_outline(color='0.7', ls='-', labels=True, figsize=(8, 8), fs=18, ax=None,
                           show_sun=False, show_xlabel=True, show_ylabel=True):
    """Plot the outline of an action diamond

    The action diamond shows :math:`J_\\phi / J_{\\rm tot}` against :math:`(J_z - J_R) / J_{\\rm tot}`, where
    :math:`J_{\\rm tot} = |J_\\phi| + J_R + J_z`, such that every bound orbit is within the outline.

    Parameters
    ----------
    color : `str`, optional
        Color of the outline, by default "0.7"
    ls : `str`, optional
        Linestyle of the outline, by default "-"
    labels : `bool`, optional
        Whether to label the corners and edges with the type of orbit found there, by default True
    figsize : `tuple`, optional
        Size of the figure, only used if ``ax`` is None, by default (8, 8)
    fs : `int`, optional
        Fontsize of the labels, by default 18
    ax : :class:`~matplotlib.axes.Axes`, optional
        Axes on which to plot, by default will create a new one
    show_sun : `bool`, optional
        Whether to mark the orbit of the Sun, calculated with ``galpy`` in its ``MWPotential2014``, by
        default False
    show_xlabel : `bool`, optional
        Whether to label the x-axis, by default True
    show_ylabel : `bool`, optional
        Whether to label the y-axis, by default True

    Returns
    -------
    ax : :class:`~matplotlib.axes.Axes`
        Axes on which the outline is plotted
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.set_aspect('equal')
    for x in [1, -1]:
        for y in [-1, 1]:
            ax.plot([0, x], [y, 0], color=color, ls=ls)

    if labels:
        for x, y, label, rotation in [
            (1.075, 0, r'$\mathrm{prograde}$', 270),
            (-1.075, 0, r'$\mathrm{retrograde}$', 90),
            (0, 1.075, r'$\mathrm{polar}$ $(J_\phi=0)$', 0),
            (0, -1.075, r'$\mathrm{radial}$ $(J_\phi=0)$', 0),
            (0.575, -0.55, r'$\mathrm{in\!-\!plane}$ $(J_z=0)$', 45),
            (-0.575, -0.55, r'$\mathrm{in\!-\!plane}$ $(J_z=0)$', -45),
            (0.575, 0.55, r'$\mathrm{circular}$ $(J_R=0)$', -45),
            (-0.575, 0.55, r'$\mathrm{circular}$ $(J_R=0)$', 45),
        ]:
            ax.text(x, y, label, fontsize=fs, va='center', ha='center', rotation=rotation)
        ax.set_xlim(-1.175, 1.175)
        ax.set_ylim(-1.175, 1.175)

    if show_sun:
        assert check_dependencies("galpy")
        from galpy.orbit import Orbit
        from galpy.potential import MWPotential2014
        sun = Orbit()
        Jr, Jz = [J(pot=MWPotential2014, type='staeckel') for J in [sun.jr, sun.jz]]
        Jphi = sun.Lz()
        Jtot = np.fabs(Jphi) + Jr + Jz
        ax.plot(Jphi / Jtot, (Jz - Jr) / Jtot, '*', ms=7, color="gold")

    if show_xlabel:
        ax.set_xlabel(r"$J_{\phi}/J_{\rm tot}$", fontsize=fs + 3)
    if show_ylabel:
        ax.set_ylabel(r"$(J_{z} - J_R)/J_{\rm tot}$", fontsize=fs + 3)

    return ax