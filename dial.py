"""Give a GPU more work, and watch the clock.

    python3 dial.py --sky    # a corner of the night sky: + is a star, a space is empty sky
    python3 dial.py 1        # do 1 sum on every spot of the sky, and time it
    python3 dial.py 64       # do 64 sums on every spot
    python3 dial.py 1024     # do 1,024 sums on every spot
    python3 dial.py          # every setting from 1 to 1,024, one after the other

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


def turn_dial(sums, sky, result):
    """Do this many sums on every spot, and print the time with one + for every millisecond."""
    work = worker(sums)
    # Off the clock: build the GPU code, then keep the card busy for a second,
    # because an idle card slows itself down and takes a moment to get back to full speed.
    ready = time.perf_counter() + 1
    while time.perf_counter() < ready:
        seconds_for(work, sky, result)
    times = sorted(seconds_for(work, sky, result) for _ in range(REPEATS))
    milliseconds = round(times[REPEATS // 2] * 1000)
    if not cupy.array_equal(result, sky):
        sys.exit("The sums changed the sky, so this timing can't be trusted.")
    label = f"{sums:,} sum{'' if sums == 1 else 's'} per spot"
    print(f"{label:<19} {milliseconds:>4} ms  {'+' * milliseconds}", flush=True)


def main():
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if choice not in ("", "--sky") and not (choice.isdecimal() and int(choice) > 0):
        sys.exit("Usage: python3 dial.py --sky, or a number of sums, like python3 dial.py 64")
    sky = make_sky()
    if choice == "--sky":
        return show(sky)
    result = cupy.empty_like(sky)
    for sums in [int(choice)] if choice else DIAL:
        turn_dial(sums, sky, result)


if __name__ == "__main__":
    main()
