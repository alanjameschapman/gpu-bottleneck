"""Find a GPU's bottleneck: give every number more work, and watch the clock.

    python dial.py --numbers    # a corner of the night sky, as the GPU sees it: 1s and 0s
    python dial.py --sky        # the same corner, with + for a star and a space for empty sky
    python dial.py              # turn the dial: 1 sum per number, then 2, 4, 8 ... 1,024

The sky is made up: 257 million random numbers, as many as there are pixels in the
NASA photo from the first video, with about as many stars.
"""
import shutil
import sys
import time

import cupy

NUMBERS = 22703 * 11299         # one number per pixel of the NASA photo
STARS = 4_570_413 / NUMBERS     # the share of them that are stars: about 1 in 56
DIAL = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
REPEATS = 5                     # time each setting this many times and keep the middle one


def make_sky():
    """One long line of numbers in the card's memory: 1 is a star, 0 is empty sky."""
    cupy.random.seed(1)         # the same sky every time
    return (cupy.random.random(NUMBERS, dtype=cupy.float32) < STARS).astype(cupy.float32)


def show(sky, star, empty):
    """Print the start of the line, broken to fit the terminal."""
    width, height = shutil.get_terminal_size()
    height = max(height - 4, 1)         # leave room for the prompt and the line below
    corner = sky[:width * height].get().reshape(height, width)
    for row in corner:
        print("".join(star if number else empty for number in row))
    print(f"{corner.size:,} of {NUMBERS:,} numbers. "
          f"The rest would fill {NUMBERS // corner.size:,} more screens.")


def worker(sums):
    """What each GPU core does: fetch a number, do some sums on it, put it back.

    Each sum is "times 1, plus 0", so a star is still a star at the end. The 1 and the 0
    are handed over at run time, so the GPU can't spot the trick and skip the work.
    """
    return cupy.ElementwiseKernel(
        "float32 number, float32 times, float32 plus", "float32 result",
        f"""
        float value = number;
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


def main():
    sky = make_sky()
    if "--numbers" in sys.argv:
        return show(sky, "1", "0")
    if "--sky" in sys.argv:
        return show(sky, "+", " ")

    result = cupy.empty_like(sky)
    print(f"{'sums per number':>15}  {'time':>9}  {'stars':>10}")
    for sums in DIAL:
        work = worker(sums)
        seconds_for(work, sky, result)      # off the clock: the first run builds the GPU code
        times = sorted(seconds_for(work, sky, result) for _ in range(REPEATS))
        stars = int(cupy.count_nonzero(result))     # also off the clock: the count never changes
        print(f"{sums:>15,}  {times[REPEATS // 2] * 1000:>6.1f} ms  {stars:>10,}", flush=True)


if __name__ == "__main__":
    main()
