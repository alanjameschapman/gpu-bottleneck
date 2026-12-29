"""Count the stars in a night sky with more and more of a GPU's cores.

A GPU's cores are laid out in groups. A Tesla T4 has 40 groups of 64 cores, which makes 2,560.
This script shows you a strip of the sky, then counts the whole sky with 1 group, then 2,
and so on up to all 40, and plots how long each count took.

    python3 count.py          # show a strip of sky, count it with more groups each time, and plot the times
    python3 count.py --sky    # fill the screen with sky: + is a star, a space is empty sky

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
STRIP = 4                       # how many lines of sky to show before counting
ROWS = 20                       # how tall the plot is, in lines
REPEATS = 7                     # time each count this many times and keep the middle one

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


def show(sky, height=None):
    """Print the start of the sky, broken to fit the terminal: + is a star, a space is empty sky."""
    width, screen = shutil.get_terminal_size()
    height = height or max(screen - 4, 1)   # leave room for the prompt and the line below
    corner = sky[:width * height].get().reshape(height, width)
    for row in corner:
        print("".join("+" if spot else " " for spot in row))
    print(f"This much sky: {rounded(corner.size)} spots. The whole sky: {SPOTS / 1e6:.0f} million. "
          f"That's {rounded(SPOTS / corner.size)} times as much.")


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
    ready = time.perf_counter() + 0.25
    while time.perf_counter() < ready:
        run()
    seconds = sorted(run() for _ in range(REPEATS))[REPEATS // 2]
    if int(tally.sum()) != stars or len(set(group.get().tolist())) != groups:
        sys.exit("The count was wrong, or ran on the wrong number of cores, so don't trust this run.")
    return seconds * 1000


def plot(times):
    """Draw one + for each count: groups along the bottom, milliseconds up the side, from zero."""
    # Pick a round number of milliseconds for each line, so the slowest count fits on the plot.
    step = next(size for size in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
                if size * ROWS >= max(times))
    width = 2 * len(times) + 8
    lines = {row: [" "] * width for row in range(1, ROWS + 2)}
    heights = [max(round(ms / step), 1) for ms in times]
    for group, height in enumerate(heights):
        lines[height][2 * group + 1] = "+"
    # Each time the number of groups doubles, write the time beside that point, or above it if there's no room.
    doubles = [count for count in (1, 2, 4, 8, 16, 32, 64, 128, 256) if count <= len(times)]
    labelled = sorted(set(doubles + [len(times)]))   # and the last point too
    for count in labelled:
        group, height = count - 1, heights[count - 1]
        label = f"{times[group]:.1f}"
        beside = [(height, 2 * group + 3)]
        above = [(height + up, 2 * group + shift) for up in (1, 2, 3) for shift in (0, 1, -1)]
        for row, start in beside + above:
            if row > ROWS + 1:
                continue
            if "".join(lines[row][start - 1:start + len(label) + 1]).strip() == "":
                lines[row][start:start + len(label)] = label
                break
    print("\n  Milliseconds to count the whole sky\n")
    top = ROWS + 1 if "".join(lines[ROWS + 1]).strip() else ROWS   # the extra line is only for a label
    for row in range(top, 0, -1):
        label = f"{row * step:g}" if row % 4 == 0 else ""
        print(f"{label:>6} |{''.join(lines[row])}".rstrip())
    print(f"{'0':>6} +{'--' * len(times)}")
    groups = range(1, len(times) + 1)
    print(" " * 8 + "".join(f"{count:>2}" if count in doubles or count == len(times) else "  " for count in groups))
    print(" " * 8 + f"groups of {CORES_PER_GROUP} cores counting".center(2 * len(times)).rstrip())
    # Under the plot, a row for each doubling. Predicted is half the time in the row above.
    print(f"\n{'Groups':>10}{'Predicted':>12}{'Actual':>10}{'Slower by':>12}")
    print(f"{1:>10}{'':>12}{times[0]:>10.1f}")
    for count in doubles[1:]:
        predicted, actual = times[count // 2 - 1] / 2, times[count - 1]
        print(f"{count:>10}{predicted:>12.1f}{actual:>10.1f}{actual / predicted - 1:>12.0%}")


def main():
    sky = make_sky()
    if "--sky" in sys.argv:
        return show(sky)
    show(sky, STRIP)
    stars = int(cupy.count_nonzero(sky))
    all_groups = cupy.cuda.Device().attributes["MultiProcessorCount"]
    times = []
    for groups in range(1, all_groups + 1):
        print(f"\rCounting the whole sky with {groups} of {all_groups} groups ", end="", flush=True)
        times.append(time_count(sky, stars, groups))
    print("\r" + " " * 50 + "\r", end="")
    plot(times)

if __name__ == "__main__":
    main()
