"""Count the stars in a made-up night sky, and see what more workers buy you.

    python3 workers.py

It draws two plots:
  1. The same sky, with more and more of the GPU's cores counting it.
  2. All the cores, with a bigger and bigger sky.

The sky is 257 million spots, as many as there are pixels in the NASA photo from the first
video. A star is a 1 and empty sky is a 0. Every spot is looked at once.
"""
import time

import cupy

SPOTS = 22703 * 11299           # one spot per pixel of the NASA photo
STARS = 4_570_413 / SPOTS       # the share of them that are stars: about 1 in 56
CORES_PER_GROUP = 64            # a T4 has 40 groups of 64 cores
THREADS = 1024                  # enough to fill one group, so two blocks can't share it
STEPS = 10                      # how many columns each plot has
ROWS = 12                       # how tall each plot is, in lines
REPEATS = 9                     # time each step this many times and keep the middle one

# One block of threads goes to one group of cores. The threads share the sky out between them:
# each looks at a spot, adds one to its tally if it is a star, and moves on to its next spot.
# The block also notes which group of cores it ran on, so we can check they were all different.
COUNT = cupy.RawKernel("""
extern "C" __global__ void count(const float* sky, unsigned int spots, int* tally, int* group) {
    unsigned int me = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int everyone = gridDim.x * blockDim.x;
    int stars = 0;
    for (unsigned int spot = me; spot < spots; spot += everyone) stars += sky[spot] > 0;
    tally[me] = stars;
    if (threadIdx.x == 0) {
        int id;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
        group[blockIdx.x] = id;
    }
}
""", "count")


def make_sky():
    cupy.random.seed(1)         # the same sky every time
    return (cupy.random.random(SPOTS, dtype=cupy.float32) < STARS).astype(cupy.float32)


def count(sky, spots, groups):
    """Count the first so many spots with so many groups of cores. Returns seconds, stars, groups used."""
    card = cupy.cuda.Device()
    tally = cupy.zeros(groups * THREADS, dtype=cupy.int32)
    group = cupy.zeros(groups, dtype=cupy.int32)

    def run():
        card.synchronize()
        start = time.perf_counter()
        COUNT((groups,), (THREADS,), (sky, cupy.uint32(spots), tally, group))
        card.synchronize()
        return time.perf_counter() - start

    # Off the clock: keep the card busy for a moment, because an idle card slows itself down.
    ready = time.perf_counter() + 0.5
    while time.perf_counter() < ready:
        run()
    seconds = sorted(run() for _ in range(REPEATS))[REPEATS // 2]
    return seconds, int(tally.sum()), len(set(group.get().tolist()))


def plot(title, labels, values, bottom):
    """Draw columns of +. Both scales start at zero and go up in equal steps."""
    print(f"\n{title}\n")
    top = max(values)
    for row in range(ROWS, 0, -1):
        label = f"{top * row / ROWS:.3g}" if row % 4 == 0 else ""
        columns = "".join(f"{'++++' if round(v / top * ROWS) >= row else '':>7}" for v in values)
        print(f"{label:>6} |{columns}".rstrip())
    print(f"{'0':>6} +{'-' * 7 * len(values)}")
    print(" " * 8 + "".join(f"{label:>7}" for label in labels))
    print(" " * 8 + bottom.center(7 * len(values)).rstrip())


def main():
    sky = make_sky()
    stars = int(cupy.count_nonzero(sky))
    all_groups = cupy.cuda.Device().attributes["MultiProcessorCount"]

    problems = []
    cores, speeds, sizes, times = [], [], [], []
    print("   cores      time   whole skies a second")
    for step in range(1, STEPS + 1):
        groups = max(1, round(all_groups * step / STEPS))
        seconds, found, used = count(sky, SPOTS, groups)
        if found != stars:
            problems.append(f"{groups} groups: found {found:,} stars, expected {stars:,}")
        if used != groups:
            problems.append(f"asked for {groups} groups of cores, but it ran on {used}")
        cores.append(f"{groups * CORES_PER_GROUP:,}")
        speeds.append(1 / seconds)
        print(f"{cores[-1]:>8} {seconds * 1000:>6.1f} ms {1 / seconds:>12.0f}", flush=True)

    print("\nmillion spots    time")
    for step in range(1, STEPS + 1):
        spots = SPOTS * step // STEPS
        seconds, _, _ = count(sky, spots, all_groups)
        sizes.append(f"{spots / 1e6:.0f}")
        times.append(seconds * 1000)
        print(f"{sizes[-1]:>13} {seconds * 1000:>5.1f} ms", flush=True)

    plot("1. Whole skies counted in a second", cores, speeds, "cores counting")
    plot("2. Milliseconds to count the sky", sizes, times, "size of the sky, in millions of spots")
    print("\nChecks passed." if not problems else "\nCHECKS FAILED:\n" + "\n".join(problems))


if __name__ == "__main__":
    main()
