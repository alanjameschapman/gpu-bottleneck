"""Find a GPU's bottleneck: do more work on every spot of sky, and watch the clock.

    python3 dial.py --sky    # a corner of the night sky: + is a star, a space is empty sky
    python3 dial.py          # turn the dial: 1 sum per spot, then 2, 4, 8 ... 1,024, and plot the times

The sky is made up: 257 million random spots, as many as there are pixels in the
NASA photo from the first video, with about as many stars. A GPU works on numbers,
so in its memory a star is a 1 and empty sky is a 0.
"""
import shutil
import sys
import time

import cupy

SPOTS = 22703 * 11299           # one spot per pixel of the NASA photo
STARS = 4_570_413 / SPOTS       # the share of them that are stars: about 1 in 56
DIAL = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
PLOT_ROWS = 15                  # how tall the plot is, in lines
REPEATS = 5                     # time each setting this many times and keep the middle one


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


def worker(sums):
    """What each GPU core does: fetch a spot, do some sums on it, put it back.

    Each sum is "times 1, plus 0", so a star is still a star at the end. The 1 and the 0
    are handed over at run time, so the GPU can't spot the trick and skip the work.
    """
    return cupy.ElementwiseKernel(
        "float32 spot, float32 times, float32 plus", "float32 result",
        f"""
        float value = spot;
        for (int i = 0; i < {sums}; i++) value = value * times + plus;
        result = value;
        """,
        f"worker_{sums}")


def seconds_for(work, sky, result):
    """Time one run. The GPU works in the background, so wait for it before each clock reading."""
    card = cupy.cuda.Device()
    card.synchronize()
    start = time.perf_counter()
    work(sky, cupy.float32(1), cupy.float32(0), result)
    card.synchronize()
    return time.perf_counter() - start


def plot(times):
    """Draw the times as columns of +, with the sums per spot along the bottom."""
    slowest = max(times)
    print()
    for row in range(PLOT_ROWS, 0, -1):
        label = f"{slowest * row / PLOT_ROWS * 1000:.0f} ms" if row % 5 == 0 else ""
        columns = "".join(f"{'+++' if round(t / slowest * PLOT_ROWS) >= row else '':>6}" for t in times)
        print(f"{label:>8} |{columns}".rstrip())
    print(f"{'0 ms':>8} +{'-' * 6 * len(times)}")
    print(" " * 10 + "".join(f"{sums:>6,}" for sums in DIAL))
    print(" " * 10 + "sums per spot".center(6 * len(times)).rstrip())


def main():
    sky = make_sky()
    if "--sky" in sys.argv:
        return show(sky)

    result = cupy.empty_like(sky)
    plotted = []
    print(f"{'sums per spot':>13}  {'time':>9}  {'stars':>10}")
    for sums in DIAL:
        work = worker(sums)
        seconds_for(work, sky, result)      # off the clock: the first run builds the GPU code
        times = sorted(seconds_for(work, sky, result) for _ in range(REPEATS))
        plotted.append(times[REPEATS // 2])
        stars = int(cupy.count_nonzero(result))     # also off the clock: the count never changes
        print(f"{sums:>13,}  {times[REPEATS // 2] * 1000:>6.1f} ms  {stars:>10,}", flush=True)
    plot(plotted)


if __name__ == "__main__":
    main()
