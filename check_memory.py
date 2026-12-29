"""Behind the scenes: is the card's memory what makes the plot level off?

    python3 check_memory.py

It counts three ways, with exactly as many looks at a spot each time:
  far    the whole sky, fetched from the card's main memory, as in count.py
  near   one small patch of sky over and over, which fits in the chip's fast cache
  small  the whole sky, but with each spot stored in a quarter of the space

"far" and "near" run the same code. Only where the spots come from is different. So if "near"
keeps speeding up after "far" has levelled off, fetching from main memory was the limit.
"""
import time

import cupy

from count import CORES_PER_GROUP, REPEATS, SPOTS, THREADS, make_sky

PATCH = 1 << 18                 # 262,144 spots = 1 MB, and a T4's cache holds 4 MB
WHOLE = 0xFFFFFFFF              # a mask that changes nothing

SOURCE = """
extern "C" __global__ void look(const %s* sky, unsigned int spots, unsigned int mask, int* tally) {
    unsigned int me = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int everyone = gridDim.x * blockDim.x;
    int stars = 0;
    for (unsigned int spot = me; spot < spots; spot += everyone) stars += sky[spot & mask] > 0;
    tally[me] = stars;
}
"""
LOOK = cupy.RawKernel(SOURCE % "float", "look")
LOOK_SMALL = cupy.RawKernel(SOURCE % "unsigned char", "look")


def speed(kernel, sky, mask, groups, expected):
    card = cupy.cuda.Device()
    tally = cupy.zeros(groups * THREADS, dtype=cupy.int32)

    def run():
        card.synchronize()
        start = time.perf_counter()
        kernel((groups,), (THREADS,), (sky, cupy.uint32(SPOTS), cupy.uint32(mask), tally))
        card.synchronize()
        return time.perf_counter() - start

    ready = time.perf_counter() + 0.5
    while time.perf_counter() < ready:
        run()
    seconds = sorted(run() for _ in range(REPEATS))[REPEATS // 2]
    assert int(tally.sum()) == expected, "wrong count"
    return 1 / seconds


def main():
    sky = make_sky()
    small = sky.astype(cupy.uint8)
    stars = int(cupy.count_nonzero(sky))
    in_patch = int(cupy.count_nonzero(sky[:PATCH]))
    in_rest = int(cupy.count_nonzero(sky[:SPOTS % PATCH]))
    near_stars = SPOTS // PATCH * in_patch + in_rest

    all_groups = cupy.cuda.Device().attributes["MultiProcessorCount"]
    print("skies counted in a second\n")
    print(f"{'cores':>7} {'far':>7} {'near':>7} {'small':>7}")
    for step in range(1, 6):
        groups = max(1, round(all_groups * step / 5))
        far = speed(LOOK, sky, WHOLE, groups, stars)
        near = speed(LOOK, sky, PATCH - 1, groups, near_stars)
        tiny = speed(LOOK_SMALL, small, WHOLE, groups, stars)
        print(f"{groups * CORES_PER_GROUP:>7,} {far:>7.0f} {near:>7.0f} {tiny:>7.0f}", flush=True)
    print(f"\nWith every core, 'far' fetched {far * SPOTS * 4 / 1e9:.0f} GB a second from the card's memory.")


if __name__ == "__main__":
    main()
