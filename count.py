"""Count the stars in a night sky with more and more of a GPU's cores.

A GPU's cores are laid out in groups. A Tesla T4 has 40 groups of 64 cores, which makes 2,560.
This script switches on 8 groups, then 16, and so on up to all 40.

    python3 count.py --sky    # see a corner of the sky: + is a star, a space is empty sky
    python3 count.py          # time how long the whole sky takes, with more groups each time

The sky is made up: 257 million spots, as many as there are pixels in the NASA photo from
the first video, with about as many stars. A GPU works on numbers, so in its memory a star
is a 1 and empty sky is a 0. Every spot is looked at once.
"""
import shutil
import sys
import time

import cupy

SPOTS = 22703 * 11299           # one spot per pixel of the NASA photo
STARS = 4_570_413 / SPOTS       # the share of them that are stars: about 1 in 56
CORES_PER_GROUP = 64            # a Tesla T4 has 40 groups of 64 cores
THREADS = 1024                  # enough to fill one group, so two blocks can't share it
COLUMNS = 5                     # how many times to count the sky, with more groups each time
ROWS = 12                       # how tall the plot is, in lines
REPEATS = 9                     # time each count this many times and keep the middle one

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
    """One long line of spots in the card's memory: 1 is a star, 0 is empty sky."""
    cupy.random.seed(1)         # the same sky every time
    return (cupy.random.random(SPOTS, dtype=cupy.float32) < STARS).astype(cupy.float32)


def rounded(count):
    """Round to three significant figures: 5,738 becomes 5,740."""
    return f"{float(f'{count:.3g}'):,.0f}"


def show(sky):
    """Print the start of the line, broken to fit the terminal: + is a star, a space is empty sky."""
    width, height = shutil.get_terminal_size()
    height = max(height - 4, 1)         # leave room for the prompt and the line below
    corner = sky[:width * height].get().reshape(height, width)
    for row in corner:
        print("".join("+" if spot else " " for spot in row))
    print(f"This screen: {rounded(corner.size)} spots of sky. The whole sky: {SPOTS / 1e6:.0f} million. "
          f"That's {rounded(SPOTS / corner.size)} more screens.")


def time_count(sky, stars, groups):
    """Count the sky with this many groups of cores, and return how many milliseconds it took."""
    card = cupy.cuda.Device()
    tally = cupy.zeros(groups * THREADS, dtype=cupy.int32)
    group = cupy.zeros(groups, dtype=cupy.int32)

    def run():
        # The GPU works in the background, so wait for it before each clock reading.
        card.synchronize()
        start = time.perf_counter()
        COUNT((groups,), (THREADS,), (sky, cupy.uint32(SPOTS), tally, group))
        card.synchronize()
        return time.perf_counter() - start

    # Off the clock: keep the card busy for a moment, because an idle card slows itself down.
    ready = time.perf_counter() + 0.5
    while time.perf_counter() < ready:
        run()
    seconds = sorted(run() for _ in range(REPEATS))[REPEATS // 2]
    if int(tally.sum()) != stars or len(set(group.get().tolist())) != groups:
        sys.exit("The count was wrong, or ran on the wrong number of cores, so don't trust this run.")
    return seconds * 1000


def plot(groups, times):
    """Draw one column of + for each count, with its time on top. The scale starts at zero."""
    heights = [round(ms / max(times) * ROWS) for ms in times]
    print("\n  Milliseconds to count the whole sky\n")
    for row in range(ROWS + 1, 0, -1):
        cells = [f"{ms:.1f}" if height + 1 == row else "++++" if height >= row else ""
                 for ms, height in zip(times, heights)]
        print("".join(f"{cell:^9}" for cell in cells).rstrip())
    print("-" * 9 * len(groups))
    print("".join(f"{count:^9,}" for count in groups).rstrip())
    print(f"groups of {CORES_PER_GROUP} cores counting".center(9 * len(groups)).rstrip() + "\n")


def main():
    sky = make_sky()
    if "--sky" in sys.argv:
        return show(sky)
    stars = int(cupy.count_nonzero(sky))
    all_groups = cupy.cuda.Device().attributes["MultiProcessorCount"]
    groups = [max(1, round(all_groups * step / COLUMNS)) for step in range(1, COLUMNS + 1)]
    times = [time_count(sky, stars, count) for count in groups]
    plot(groups, times)


if __name__ == "__main__":
    main()
