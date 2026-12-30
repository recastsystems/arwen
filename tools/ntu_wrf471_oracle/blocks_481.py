#!/usr/bin/env python3
"""Write gpuwm/core/kernels/ntu_wrf481.cuh from f2cu.py's transcription of WRF v4.8.1.

v4.8.1 adds one thing to NTU's statements, the radar reflectivity and the effective radii at the end of NTU_MICRO, and
takes LOG_GAMMA from the compiler in place of its own GAMLN.  Everything else is v4.8.0's.  So the kernel is not kept
twice: this file holds the new statements, by place, and gpuwm.mp_generations puts them into ntu.cu and
ntu_parallel.cuh at load.  tests/test_mp_generations.py holds the result to the transcription's digest.

usage: blocks_481.py build/ntu481/ntu_gen.cuh   (generate.py --wrf 4.8.1)
"""
import argparse
import hashlib
from pathlib import Path

from generate import EXPECTED_BY_WRF

ROOT = Path(__file__).resolve().parents[2]
AT = "[(K) - (KTS)]"

HEAD = """// WRF v4.8.1 phys/module_mp_ntu.F: the statements v4.8.1 adds to v4.8.0, by place.
// Public domain; written by tools/ntu_wrf471_oracle/blocks_481.py from f2cu.py's transcription,
// SHA256 {digest}
// gpuwm.mp_generations puts each block into ntu.cu and ntu_parallel.cuh.  Do not edit the blocks by hand.
"""

#: NTU's logarithm of the gamma function.  WRF v4.8.1 takes the compiler's; the proof arm needs one that is the same on
#: every card and rounds once.
RUNTIME = """//@ runtime
// ln Gamma(x) for x > 0, evaluated in binary64 and rounded once.  Near 1 and 2, where it is zero, the Taylor series about
// 2 keeps the relative precision (its coefficients are (zeta(k)-1)/k, from their own sums); from 10 up it is Stirling's
// series; the recurrence Gamma(x+1) = x Gamma(x) leads there from the values between.
NTU_DEV_BIG float ntu_log_gamma(float X) {{
    static const double C[{count}] = {{{series}}};
    double y = (double)X, back = 0.0;
    if (!(X > 0.0f)) return lgammaf(X);
    if (y < 2.5) {{
        while (y < 1.5) {{ back += NTU_LOG(y); y += 1.0; }}
        const double z = y - 2.0;
        double s = 0.0;
        for (int k = {last}; k >= 0; --k) s = C[k] + z * s;
        return (float)(z * s - back);
    }}
    double p = 1.0;
    while (y < 10.0) {{ p *= y; y += 1.0; }}
    const double r = 1.0 / y, q = r * r;
    const double tail = r * (1.0 / 12.0 - q * (1.0 / 360.0 - q * (1.0 / 1260.0 - q * (1.0 / 1680.0
                        - q * (1.0 / 1188.0 - q * (691.0 / 360360.0 - q * (1.0 / 156.0)))))));
    return (float)((((y - 0.5) * NTU_LOG(y) - y) + 0.91893853320467274178) + (tail - (p > 1.0 ? NTU_LOG(p) : 0.0)));
}}
#define NTU_LGAMMAF(x) ntu_log_gamma(x)
#define NTU_ATANF(x)  ((float)atan((double)(x)))
"""


def series(terms=34):
    """ln Gamma(2+z) = z * sum C[k] z^k: 1 - Euler's constant, then (-1)^k (zeta(k)-1)/k."""
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    # Euler-Maclaurin sums from n = 2 on, with the tail from N.
    N = 40
    bernoulli = [Decimal(1)/6, Decimal(-1)/30, Decimal(1)/42, Decimal(-1)/30, Decimal(5)/66, Decimal(-691)/2730, Decimal(7)/6]
    def zeta_less_one(s):
        total = sum(Decimal(n)**(-s) for n in range(2, N))
        total += Decimal(N)**(1-s)/(s-1)+Decimal(N)**(-s)/2
        rise, fact = Decimal(s), Decimal(2)
        for j, b in enumerate(bernoulli, 1):
            total += b*rise/fact*Decimal(N)**(-s-2*j+1)
            rise *= (s+2*j-1)*(s+2*j)
            fact *= (2*j+1)*(2*j+2)
        return total
    euler = sum(Decimal(1)/n for n in range(1, N+1))-Decimal(N).ln()-Decimal(1)/(2*N)
    for j, b in enumerate(bernoulli, 1):
        euler += b/(2*j)*Decimal(N)**(-2*j)
    out = [1-euler]
    for k in range(2, terms+1):
        out.append((-1)**k*zeta_less_one(k)/k)
    return [repr(float(c)) for c in out]


def between(text, first, last):
    """The lines behind ``first`` up to the line ``last``."""
    if text.count(first) != 1:
        raise ValueError(f"{first!r} occurs {text.count(first)} times")
    rest = text.split(first, 1)[1]
    return rest[:rest.index(last)]


def blocks(generated):
    micro = generated[generated.index("// WRF SUBROUTINE NTU_MICRO"):]
    micro = micro[micro.index("{\n")+2:]
    decl, body = micro.split("    { const int ntu_hi_k = KTE;", 1)
    final = body[body.rindex(f"        TK3D{AT} = TAIR{AT};\n"):]
    lines = decl.splitlines(True)
    first = next(i for i, line in enumerate(lines) if " SMLF[" in line)
    last = next(i for i, line in enumerate(lines) if " FDBZH[" in line)
    rows = [("arrays", "".join(lines[first:last+1])),
            ("mixture", "".join(line for line in lines if line.startswith("    const float MIX")))]
    call = lambda name: next(line for line in final.splitlines(True) if line.lstrip().startswith(name))
    rows.append(("clear", between(final, f"        QV3D{AT} = QVAP{AT};\n", f"        if (((QC3D{AT} >= NTU_QSMALL)")))
    for name, solve, before in (("rain", "ntu_solve_afar(", ""), ("ice", "ntu_solve_afai(", f"            EFRI3D{AT} = "),
                                ("snow", "ntu_solve_afas(", f"            EFRS3D{AT} = "),
                                ("graupel", "ntu_solve_afag(", ""), ("hail", "ntu_solve_afah(", "")):
        text = between(final, call(solve), "        } else {\n            Q")
        if before:
            text = text[text.index(before):]
        rows.append((name, text))
    rows.append(("cloud", between(final, call("ntu_solve_afac("), "        } else {\n            Q")))
    rows.append(("sum", between(final, f"            AFAH{AT} = 0.0f;\n        }}\n", f"        if (((QC3D{AT} + QR3D{AT}) < NTU_QSMALL)")))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("generated", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT/"gpuwm/core/kernels/ntu_wrf481.cuh")
    args = ap.parse_args()
    raw = args.generated.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_BY_WRF["4.8.1"]:
        raise ValueError(f"{args.generated}: not the pinned WRF v4.8.1 transcription")
    text = raw.decode()
    params = "".join(line for line in text.splitlines(True)
                     if line.startswith(("#define NTU_MLRA ", "#define NTU_DBZWL ", "#define NTU_ZXMIN ")))
    c = series()
    out = HEAD.format(digest=digest)+RUNTIME.format(count=len(c), last=len(c)-1, series=", ".join(c))
    out += "//@ params\n"+params
    for name, block in blocks(text):
        out += f"//@ {name}\n"+block
    args.out.write_text(out+"//@ end\n", newline="\n")
    print(args.out, hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
