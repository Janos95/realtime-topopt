"""Numerical checks independent of driver-specific fingerprints. Run via check.sh."""
from array import array
from collections import namedtuple
from math import isclose, isfinite, sqrt
from pathlib import Path
from subprocess import run
from sys import argv
from tempfile import TemporaryDirectory


def session(commands):
    script = root / "case.txt"
    script.write_text(commands)
    check = run([argv[1], script, root], text=True, capture_output=True)
    if check.returncode or "WebGPU error" in check.stderr or "device lost" in check.stderr:
        raise RuntimeError(check.stderr)
    return check.stdout


def field(name):
    return array("f", (root / name).read_bytes())


Diagnostics = namedtuple("Diagnostics", "ff fu ru rr volume perimeter mass phase "
                                        "rz ribbon previousScale ray inertia relaxation carry scale")


def diagnostics(name):
    return Diagnostics(*field(name + ".diag"))


def check_cost():
    # Evaluate volume and the discrete interface energy on the actual
    # frozen field, including one copy of each edge (Neumann boundary).
    p = field("fine.phi")
    nx, ny = 64, 32
    volume = 36 * sum(x*x for x in p) / len(p)
    edges = sum((x-p[i-d])**2 for i, x in enumerate(p)
                for d, n in ((1, nx), (nx, ny), (nx*ny, ny)) if (i//d) % n)
    well = sum((x*(1-x))**2 for x in p)
    perimeter = 0.35 * (0.475*edges + well/0.95) / (sqrt(2)/6 * ny**2)
    totals = diagnostics("fine")
    assert isclose(volume, totals.volume, rel_tol=2e-6), (volume, totals.volume)
    assert isclose(perimeter, totals.perimeter, rel_tol=2e-6), (perimeter, totals.perimeter)


with TemporaryDirectory() as directory:
    root = Path(directory)
    # Uniform cantilever. The two free Z faces are symmetric. Reusing the
    # last element's forces on the outermost nodes breaks this symmetry.
    # Independent Q1 assembly with E = 0.0001 + 0.9999 * 0.5², nu = 0.3.
    session("""grid 16 8 8
param designStep 0
support 0 0 0 0 1 1
load 0.92 0.5 0.5 0.06 -1 1
init
steps 100
dump beam
""")
    v = field("beam.v")
    tip = len(v)//3 + 4*32 + 16
    assert isclose(v[tip], v[tip+8*9*32], rel_tol=1e-4), "asymmetric end faces"
    assert isclose(diagnostics("beam").fu, 15.03816407 * 0.25 / 0.250075, rel_tol=1e-4), "uniform Q1 compliance"

    # Add a single-cell beam on an edge of a soft cube. Arithmetic
    # averaging can make the coarse correction diverge on this test.
    # The reference is an independent Q1 solve with one nodal force.
    session("""grid 8 8 8
param designStep 0
param phi0 0.05
support 0 0 0 0 1 1
load 1 0 0 0 0 1
init
prim 1 1 0 0 0 1 0.125 0.125 0 0 0 0 0
setprims 0 1
steps 192
dump rod
""")
    r = diagnostics("rod")
    assert field("rod.phi").count(1) == 8
    assert isclose(r.fu + r.ru, 481.981161, rel_tol=0.005)
    assert r.rr < 0.01 * r.ff, sqrt(r.rr / r.ff)

    # Uniform compression with zero Poisson ratio. A load scaled by t
    # gives J(x) = t² E(.5)/E(x) + (1-emin) x²/E(.5) for uniform phase x.
    # At the stationary solution E(x) = t E(.5). Check both the fixed
    # point and a load edit with several relaxations per stress refresh.
    e = 0.250075
    for n, reuse in ((8, 1), (16, 5)):
        trace = session(f"""grid {n} {n} {n}
param nu 0
param gamma 0
param volPenalty {0.9999/e}
param designStep 0
param sparse 1
param stateEvery {reuse}
support 0 0 0 1 0 1
load 0.5 1 0.5 {1-1/n} {1-1/n} 1
init
steps 96
dump equilibrium
param designStep 1
trace
steps 78
dump fixed
load 0.5 1 0.5 {1-1/n} {1-1/n} 1.2
trace
steps 95
dump compressed
""")
        # Both changes occur partway through a group of relaxations.
        assert trace.count("state resrest TOP=1") == 2, "changed parameters or load reused a stale stress"
        assert isclose(diagnostics("equilibrium").fu, 1/(n*e), rel_tol=2e-5)
        assert max(abs(x-0.5) for x in field("fixed.phi")) < 1e-3
        target = sqrt((1.2*e-1e-4)/0.9999)
        assert max(abs(x-target) for x in field("compressed.phi")) < 0.003

    # A constant traction gives the same linear displacement on both
    # grids. Adjust the patch width to keep half-weight edge nodes
    # when switching grids. Check after relaxation, since restriction
    # and prolongation can cancel each other's indexing errors.
    trace = session("""grid 16 16 16
param nu 0
param designStep 0
param coarseOnMove 2
support 0 0 0 1 0 1
load 0.5 1 0.5 0.9375 0.9375 1
init
steps 96
dump full
load 0.5 1 0.5 0.875 0.875 1
trace
steps 1
dump back
""")
    assert "restrict basis DOWN=1" in trace
    assert max(abs(x-y) for x, y in zip(field("full.v"), field("back.v"))) < 1e-5

    setup = """grid 64 32 32
param sparse 1
param stateEvery 5
support 0 0 0 0 1 1
load 0.92 0.5 0.5 0.06 -1 1
"""
    # The low half of this phase's f32 encoding is a half-precision
    # NaN. A saved design must never be decoded as previous motion.
    session(setup + """param designStep 0
param phi0 0.4999847412109375
param coarseOnMove 4
init
steps 8
load 0.8 0.5 0.5 0.06 -1 1
steps 8
dump resumed
""")
    assert all(isfinite(v) for v in field("resumed.v")), "decoded a phase as momentum"

    # Pausing between an edit and its first update must not change
    # the warp or perform it again when optimization resumes.
    drag = """load 0.92 0.5 0.5 0.06 -1 1
init
steps 38
load 0.85 0.7 0.6 0.06 -1 1
"""
    trace = session(setup + "param followLoad 1\nparam coarseOnMove 8\n" +
                    drag + "dump tip\ncontrols\ndump held\ncontrols\ntrace\nsteps 14\ndump paused\n" +
                    drag + "trace\nsteps 14\ndump live\n")
    assert field("tip.phi") != field("held.phi")
    assert trace.count("restrict follow") == 1, "a paused edit must already be on the drag grid"
    for ext in (".phi", ".v"):
        assert field("paused"+ext) == field("live"+ext), "pause changed the trajectory"

    # Move a uniform beam off a free face in quarter-cell increments,
    # without optimization. Interpolate stiffness (phi squared) against
    # empty space. The patch starts at x=54, so x=27 moves half as far.
    pulls = "".join(f"load 0.875 0.5 {0.9375-i/128} 0.0625 -1 1\ncontrols\ndump pull{i}\n"
                    for i in range(1, 9))
    session("""grid 64 32 32
param followLoad 1
param phi0 1
param designStep 0
support 0 0 0 0 1 1
load 0.875 0.5 0.9375 0.0625 -1 1
init
""" + pulls)
    for i in range(1, 9):
        p = field(f"pull{i}.phi")
        edge = p[-64:]  # outer row, x from the support to the tip of the beam
        assert edge[0] == 1 and p[-1-8*64*32] == 1, "lost support or interior material"
        assert isclose(edge[27]**2, 0.875**i, rel_tol=2e-5), "expected half motion at half span"
        assert isclose(edge[-1]**2, 0.75**i, rel_tol=2e-5), "material stuck to the free face"

    # Reuse the hierarchy after the active grid has changed twice.
    # Neither the old corrections nor the saved fine detail may leak
    # into the new run, even partway through a coarse visit.
    session(setup + """param coarseStart 33
param quarterStart 8
param coarseOnMove 6
init
steps 46
dump clean
load 0.7 0.31 0.64 0.06 -1 1
steps 4
load 0.92 0.5 0.5 0.06 -1 1
init
steps 46
dump again
""")
    for ext in (".phi", ".v"):
        assert field("clean"+ext) == field("again"+ext), "stale correction after restart"

    # A zero correction must be the identity even across two changes of
    # direction during a coarse visit, repeated displays and a region edit.
    trace = session(setup + """param coarseStart 44
param quarterStart 12
param coarseOnMove 5
init
steps 96
dump before
param designStep 0
load 0.91 0.48 0.47 0.06 -1 1
trace
steps 2
dump during
load 0.92 0.49 0.51 0.06 -1 1
steps 5
dump resumed
steps 3
dump fine
prim 1 2 0.25 0 0 0.75 1 1 0 0 0 0 0
setprims 0 1
steps 6
dump masked
clear
steps 8
dump cleared
""")
    assert "restrict basis DOWN=1" in trace, "load edit never visited the coarse grid"
    base = field("before.phi")
    for label in ["during", "resumed", "fine", "cleared"]:
        assert field(label+".phi") == base, f"lost fine detail at {label}"
    assert field("masked.phi") != base, "void was not imposed"
    check_cost()

    # Retain material hidden by a pad when its buffer grows, including
    # across a change of depth enabled after initialization.
    trace = session(setup + """init
steps 36
param designStep 0
dump free
param loadPad 2
steps 1
dump small
param loadPad 6
steps 1
dump large
param coarseOnMove 3
load 0.8 0.4 0.47 0.06 -1 1
trace
steps 3
param loadPad 0
steps 1
dump restored
param followLoad 1
load 0.9 0.63 0.32 0.06 -1 1
trace
dump moved
""")
    free = field("free.phi")
    assert 0 < field("small.phi").count(1) < field("large.phi").count(1)
    assert field("restored.phi") == free, "lost the free design behind the pad"
    assert "restrict follow" in trace and field("moved.phi") != free

    # Even when a fixed solid ends between coarse cells, prolonging
    # constant material must not open a crack along its underside.
    session(setup + """param coarseStart 30
param phi0 1
param designStep 0
prim 1 1 0.25 0.40625 0.25 1.75 0.65625 0.75 0 0 0 0 0
setprims 0 1
init
steps 1
dump solid
""")
    assert max(abs(1-x) for x in field("solid.phi")) < 2e-6, "gap next to a fixed solid"

    # Crossing an integral height used to change an entire layer of
    # free material on the underside of the deck, even for a tiny drag.
    for height in (1.0, 27.5/32):
        session(f"""grid 64 32 32
param loadPad 2
param surfacePad 1
support 0 0 0 0.05 0 1
support 0.95 0 0 1 0 1
load 0.5 {height} 0.5 0.96 0.96 1
init
steps 80
param designStep 0
dump slab
load 0.5 {height-1e-7} 0.5 0.96 0.96 1
steps 1
dump fraction
load 0.5 {height} 0.5 0.96 0.96 1
steps 1
dump back
""")
        slab = field("slab.phi")
        if height < 1:
            # The mixed layer must admit both struts and gaps below the deck.
            layer = [slab[(z*32+25)*64+x]**2 for z in range(1,31) for x in range(2,62)]
            assert isclose(min(layer), 0.5, abs_tol=1e-6) and max(layer) > 0.52, (min(layer), max(layer))
        change = max(abs(a*a-b*b) for a, b in zip(slab, field("fraction.phi")))
        assert 0 < change < 4e-6, f"discontinuous slab coverage {change}"
        assert max(abs(a-b) for a, b in zip(slab, field("back.phi"))) < 1e-6

    # Partial tiles, a short final mask word and overlapping solid, void
    # and free overrides at the far corner. Later primitives take priority.
    session("""grid 40 24 24
param designStep 0
support 0 0 0 0 1 1
load 0.75 0.5 0.5 0.08 -1 1
init
steps 2
dump unmasked
prim 1 1 1.5 0.75 0.5 2 1 1 0 0 0 0 0
prim 1 2 1.5 0.875 0.5 2 1 1 0 0 0 0 0
prim 1 0 1.5 0.96 0.5 2 1 1 0 0 0 0 0
setprims 0 1
steps 1
dump override
clear
steps 1
dump original
""")
    original = field("unmasked.phi")
    assert field("original.phi") == original
    expected = original[:]
    for z in range(12, 24):
        for y in range(18, 23):
            for x in range(36, 40):
                expected[(z*24+y)*40+x] = 1 if y < 21 else 0
    assert field("override.phi") == expected, "incorrect region precedence or edge mask"

    # A fractional deck and its clearance override a sleeve across a 32-bit
    # mask boundary. Both box faces land on cell centers. The last restores free phase.
    session("""grid 64 64 16
param designStep 0
param phi0 0.375
support 0 0 0 0 1 1
load 0.75 0.5 0.5 0.08 -1 1
init
prim 5 1 0.5 0.5234375 0 0.5 0.5234375 0.25 0.03125 0.0078125 0 0 0
prim 2 1 0 0.51953125 0.125 1 0.51953125 0.125 0.125 0.0625 2 0.046875 1
prim 1 2 0.5 0.4921875 0 1 0.5078125 1 0 0 0 0 0
prim 1 0 0.5 0.5078125 0 1 0.5234375 1 0 0 0 0 0
setprims 0 1
steps 1
dump across
""")
    deck = field("across.phi")
    assert deck[31:4096:64].tolist() == [0.375]*29 + [1, 1, 1, 1, 0.5, 0, 0] + [0.375]*28
    assert deck[32:4096:64].tolist() == [0.375]*29 + [1, 1, 0, 0.375, 0.375, 0, 0] + [0.375]*28

    # A change of force alone must reach the next cycle even when we
    # reuse the same ribbon geometry and dispatches. ff is quadratic.
    ribbon = "prim 2 1 0.25 0.9 0.5 1.75 0.9 0.5 0.25 0.125 3 0 0"
    trace = session(f"""grid 32 16 16
param designStep 0
support 0 0 0 0 1 1
{ribbon}
setprims 1 1
init
steps 1
dump ribbonForce
{ribbon}
setprims 1 1
trace
{ribbon}
setprims 1 2.5
steps 1
dump stronger
""")
    assert "regupd" not in trace, "a repeated mask restarted the edit"
    ff = diagnostics("ribbonForce").ff
    assert ff > 0 and isclose(diagnostics("stronger").ff, 6.25*ff, rel_tol=2e-6)

    # The wrist and its pin load translate together by two cells.
    # Applying the second part of the edit must not count the motion twice.
    session("""grid 64 32 32
param coarseStart 20
param coarseOnMove 16
support 0 0 0 0 1 1
load 0.75 0.375 0.5 0.0625 0.25 1
prim 5 1 1.5 0.5 0.34375 1.5 0.5 0.65625 0.1875 0.078125 0 0 0
setprims 0 1
init
steps 1
dump pin
prim 5 1 1.5 0.5625 0.34375 1.5 0.5625 0.65625 0.1875 0.078125 0 0 0
setprims 0 1
dump wrist
load 0.75 0.4375 0.5 0.0625 0.25 1
dump wristLoad
steps 1
dump shifted
""")
    assert diagnostics("wrist").relaxation == diagnostics("wristLoad").relaxation > 0
    for label, y in [("pin", 16), ("shifted", 18)]:
        start = (16*32+y)*64 + 48
        rim = field(label + ".phi")[start:start+6]
        assert rim[0] == 0 and 0 < rim[2] < 1 and rim[4] > 0.99 and 0 < rim[5] < 1, rim

    # Moving a load half a cell across the deck splits the forces on
    # its two edges. Neither the slab nor the design below should move.
    trace = session("""grid 64 32 32
param loadPad 2
param surfacePad 1
param followLoad 1
param designStep 0
support 0 0 0 1 0 1
load 0.25 0.75 0.5 0.125 0.25 0.47 0.53
init
steps 1
dump truck
load 0.2578125 0.75 0.5 0.125 0.25 0.47 0.53
trace
dump halfCell
""")
    u = field("truck.phi")
    assert u.count(1) == 2*64*32 and u == field("halfCell.phi")
    assert "follow" not in trace, "a lateral load edit warped the deck"
    uniform = (0.53**2 + 2*0.47*0.53) / (65*33)
    for label, width in [("truck", 9), ("halfCell", 8.5)]:
        norm = uniform + (0.47/81)**2 * width * 9
        assert isclose(diagnostics(label).ff, norm, rel_tol=2e-6)

    # A point between eight nodes should be exactly a trilinear combination
    # of their loads. Check both the norm and the work using the returned u.
    session("""grid 32 16 16
param designStep 0
support 0 0 0 0 1 1
load 0.7734375 0.53125 0.421875 0 0 2
init
steps 80
dump point
""")
    u, totals = field("point.v"), diagnostics("point")
    work = norm = 0
    for x, wx in [(24, 0.25), (25, 0.75)]:
        for y in (8, 9):
            for z, wz in [(6, 0.25), (7, 0.75)]:
                f = -2 * wx * 0.5 * wz
                work += f * u[len(u)//3 + (z*17+y)*48+x]
                norm += f*f
    assert isclose(norm, totals.ff, rel_tol=1e-6), (norm, totals.ff)
    assert isclose(work, totals.fu, rel_tol=1e-4), (work, totals.fu)

    # Coarse snapshots must include the accumulated smooth displacement
    # and must not perturb later corrections. At a coincident node the
    # displacement halves on each finer level in unit-element coordinates.
    opening = setup + """param coarseStart 96
param quarterStart 64
param designStep 0
load 0.75 0.5 0.5 0 0 1
init
"""
    session(opening + """steps 60
dump quarter
steps 32
dump half
steps 12
dump with_reads
""")
    for label, factor in (("quarter", 4), ("half", 2)):
        u = field(label+".v")
        work = -factor * u[len(u)//3 + (16*33+16)*80+48]
        assert isclose(work, diagnostics(label).fu, rel_tol=2e-4), (label, work)
    session(opening + "steps 104\ndump no_reads\n")
    for ext in (".phi", ".v"):
        assert field("with_reads"+ext) == field("no_reads"+ext), "snapshot changed the iterate"

    # Grab the beam while it is still on the quarter grid. The edit
    # switches to half resolution. With optimization frozen only the
    # motion of the material can bring the tip along with the load.
    session("""grid 128 64 64
param followLoad 1
param coarseStart 100
param quarterStart 60
param coarseOnMove 24
support 0 0 0 0 1 1
load 0.92 0.4 0.5 0.06 -1 1
init
steps 40
dump before
param designStep 0
load 0.92 0.65 0.5 0.06 -1 1
steps 1
dump after
""")
    def tip_height(name):
        phi = field(name + ".phi")
        mass = [sum(phi[(z*64+y)*128+x]**2 for z in range(64) for x in range(112, 124)) for y in range(64)]
        return sum((y+0.5)*v for y,v in enumerate(mass)) / (64*sum(mass))

    assert tip_height("after") - tip_height("before") > 0.1, "lost load motion on the first change of depth"

    # Move off the initial patch twice within the normal reuse interval.
    # The local residual must be recomputed immediately on each edit.
    trace = session(setup + """init
steps 120
param designStep 0
load 0.92 0.465 0.5 0.06 -1 1
trace
load 0.92 0.47 0.47 0.06 -1 1
trace
steps 80
dump sparse
param sparse 0
steps 80
dump dense
""")
    top = [l for l in trace.splitlines() if l.startswith("state resrest ") and "TOP=1" in l]
    assert len(top) == 2 and all("SPARSE=1" in l for l in top), top
    assert field("sparse.phi") == field("dense.phi")
    a, b = diagnostics("sparse"), diagnostics("dense")
    ca, cb = a.fu+a.ru, b.fu+b.ru
    assert cb > 0 and isclose(ca, cb, rel_tol=0.002), (ca, cb)
    assert b.rr < 1e-4*b.ff, sqrt(b.rr/b.ff)
    print(f"ok       hierarchy, costs and sparse edits (compliance error {abs(ca/cb-1):.3%})")
