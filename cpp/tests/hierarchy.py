"""Numerical checks independent of driver-specific fingerprints. Run via check.sh."""
from array import array
from math import isclose, sqrt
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
    slots = field("fine.S")
    assert isclose(volume, slots[131], rel_tol=2e-6), (volume, slots[131])
    assert isclose(perimeter, slots[132], rel_tol=2e-6), (perimeter, slots[132])


with TemporaryDirectory() as directory:
    root = Path(directory)
    # Uniform cantilever. The two free Z faces are symmetric. Reusing the
    # last element's forces on the outermost nodes breaks this symmetry.
    # Independent Q1 assembly with E = 0.25 (packed half), nu = 0.3.
    session("""grid 16 8 8
param scaleMax 0
support 0 0 0 0 1 1
load 0.92 0.5 0.5 0.06 -1 1
init
steps 100
dump beam
""")
    v = field("beam.v")
    tip = len(v)//3 + 4*32 + 16
    assert isclose(v[tip], v[tip+8*9*32], rel_tol=1e-4), "asymmetric end faces"
    assert isclose(field("beam.S")[128], 15.03816407, rel_tol=1e-4), "uniform Q1 compliance"

    setup = """grid 64 32 32
param sparse 1
param stateEvery 5
support 0 0 0 0 1 1
load 0.92 0.5 0.5 0.06 -1 1
"""
    # A zero correction must be the identity even across two changes of
    # direction during a coarse visit, repeated displays and a region edit.
    trace = session(setup + """param coarseStart 44
param coarseStart2 12
param coarseOnMove 5
init
steps 96
dump before
param scaleMax 0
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
param scaleMax 0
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
param scaleMax 0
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
param scaleMax 0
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
param scaleMax 0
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

    # A point between eight nodes should be exactly a trilinear combination
    # of their loads. Check both the norm and the work using the returned u.
    session("""grid 32 16 16
param scaleMax 0
support 0 0 0 0 1 1
load 0.7734375 0.53125 0.421875 0 0 2
init
steps 80
dump point
""")
    u, slots = field("point.v"), field("point.S")
    work = norm = 0
    for x, wx in [(24, 0.25), (25, 0.75)]:
        for y in (8, 9):
            for z, wz in [(6, 0.25), (7, 0.75)]:
                f = -2 * wx * 0.5 * wz
                work += f * u[len(u)//3 + (z*17+y)*48+x]
                norm += f*f
    assert isclose(norm, slots[127], rel_tol=1e-6), (norm, slots[127])
    assert isclose(work, slots[128], rel_tol=1e-4), (work, slots[128])

    # Coarse snapshots must include the accumulated smooth displacement
    # and must not perturb later corrections. At a coincident node the
    # displacement halves on each finer level in unit-element coordinates.
    opening = setup + """param coarseStart 96
param coarseStart2 64
param scaleMax 0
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
        assert isclose(work, field(label+".S")[128], rel_tol=2e-4), (label, work)
    session(opening + "steps 104\ndump no_reads\n")
    for ext in (".phi", ".v"):
        assert field("with_reads"+ext) == field("no_reads"+ext), "snapshot changed the iterate"

    # Move off the initial patch twice within the normal reuse interval.
    # The local residual must be recomputed immediately on each edit.
    trace = session(setup + """init
steps 120
param scaleMax 0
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
    a, b = field("sparse.S"), field("dense.S")
    ca, cb = a[128]+a[129], b[128]+b[129]
    assert cb > 0 and isclose(ca, cb, rel_tol=0.002), (ca, cb)
    assert b[130] < 1e-4*b[127], sqrt(b[130]/b[127])
    print(f"ok       hierarchy, costs and sparse edits (compliance error {abs(ca/cb-1):.3%})")
