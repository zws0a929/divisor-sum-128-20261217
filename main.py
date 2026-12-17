"""Sum of positive divisors sigma(X) for up to 128 integers below 2^62.

Reads /input/<id>.in (the only file in /input): line 1 is N, then N
integers. Writes N lines to /output/<id>.out. argv[1]/argv[2] override
the input/output paths for local testing.

Factorisation: batched trial division by small primes (one gcd against
a primorial chunk), deterministic Miller-Rabin for < 2^64, and Brent's
variant of Pollard's rho with batched gcd for the hard remainder.
"""

import os
import sys
from math import gcd, isqrt


def _small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i, v in enumerate(sieve) if v]


SMALL = _small_primes()
# Primorial chunks: gcd(n, chunk) != 1 tells us a small factor exists.
CHUNKS = []
_chunk = 1
for _p in SMALL:
    if _chunk > (1 << 200):
        CHUNKS.append(_chunk)
        _chunk = 1
    _chunk *= _p
CHUNKS.append(_chunk)

# Deterministic Miller-Rabin bases for n < 2^64.
MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of composite n."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    # Batch 128 sequence steps per gcd; q accumulates the differences.
    y, c, m = 2, 1, 128
    while True:
        g = r = q = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        # Degenerate polynomial for this n; try the next one.
        c += 1
        y = 2 + c


def factor_into(n, out):
    """Append prime factors of n (with multiplicity) to out."""
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    r = isqrt(n)
    if r * r == n:
        factor_into(r, out)
        factor_into(r, out)
        return
    d = pollard_brent(n)
    factor_into(d, out)
    factor_into(n // d, out)


def sigma(n):
    if n == 1:
        return 1
    factors = []
    rest = n
    for chunk in CHUNKS:
        if rest == 1:
            break
        if gcd(rest, chunk) == 1:
            continue
        for p in SMALL:
            if p * p > rest:
                break
            while rest % p == 0:
                factors.append(p)
                rest //= p
        # One pass over SMALL covers every chunk's primes.
        break
    if rest > 1:
        if rest < 1000 * 1000 or is_prime(rest):
            factors.append(rest)
        else:
            factor_into(rest, factors)
    factors.sort()
    result = 1
    i = 0
    while i < len(factors):
        p = factors[i]
        term = 1
        power = 1
        while i < len(factors) and factors[i] == p:
            power *= p
            term += power
            i += 1
        result *= term
    return result


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        name = next(f for f in os.listdir("/input") if f.endswith(".in"))
        in_path = os.path.join("/input", name)
        out_path = os.path.join("/output", name[:-3] + ".out")
    with open(in_path, "rb") as fh:
        data = fh.read().split()
    numbers = list(map(int, data[1:1 + int(data[0])])) if data else []
    cache = {}
    lines = []
    for x in numbers:
        value = cache.get(x)
        if value is None:
            value = sigma(x)
            cache[x] = value
        lines.append(str(value))
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
