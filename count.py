"""Count the stars in a made-up night sky on a GPU, and watch the clock.

    python3 count.py --sky    # see a corner of the sky: + is a star, a space is empty sky
    python3 count.py 1        # check every spot of the sky for a star, once
    python3 count.py 64       # check every spot 64 times
    python3 count.py 1024     # check every spot 1,024 times
    python3 count.py          # every setting from 1 to 1,024, one after the other

The sky is 257 million random spots, as many as there are pixels in the
NASA photo from the first video, with about as many stars. A GPU works on numbers,
so in its memory a star is a 1 and empty sky is a 0.
"""
import shutil
import sys
import time

import cupy

SPOTS = 22703 * 11299           # one spot per pixel of the NASA photo
STARS = 4_570_413 / SPOTS       # the share of them that are stars: about 1 in 56
CHECKS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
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


def worker(checks):
    """What each GPU core does: pick up one spot, check it for a star, put its tally down.

    It picks the spot up once, however many times it checks it. A star is a 1 and empty sky
    is a 0, so adding the spot to the tally adds one for a star and nothing for empty sky.
    """
    return cupy.ElementwiseKernel(
        "float32 spot", "float32 tally",
        f"""
        float count = 0;
        for (int check = 0; check < {checks}; check++) count += spot;
        tally = count;
        """,
        f"worker_{checks}")


def seconds_for(work, sky, tally):
    """Time one run. The GPU works in the background, so wait for it before each clock reading."""
    card = cupy.cuda.Device()
    card.synchronize()
    start = time.perf_counter()
    work(sky, tally)
    card.synchronize()
    return time.perf_counter() - start


def check_sky(checks, sky, tally):
    """Check every spot this many times, then print the stars found and the time it took."""
    work = worker(checks)
    # Off the clock: build the GPU code, then keep the card busy for a second,
    # because an idle card slows itself down and takes a moment to get back to full speed.
    ready = time.perf_counter() + 1
    while time.perf_counter() < ready:
        seconds_for(work, sky, tally)
    times = sorted(seconds_for(work, sky, tally) for _ in range(REPEATS))
    milliseconds = round(times[REPEATS // 2] * 1000)
    # A star was counted at every check, so its tally equals the number of checks.
    stars = int(cupy.count_nonzero(tally == checks))
    print(f"Checked every spot {checks:,} time{'' if checks == 1 else 's'}. "
          f"Found {stars / 1e6:.2f} million stars.")
    print(f"{milliseconds} milliseconds  {'+' * milliseconds}\n", flush=True)


def main():
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if choice not in ("", "--sky") and not (choice.isdecimal() and int(choice) > 0):
        sys.exit("Usage: python3 count.py --sky, or a number of checks, like python3 count.py 64")
    sky = make_sky()
    if choice == "--sky":
        return show(sky)
    tally = cupy.empty_like(sky)
    for checks in [int(choice)] if choice else CHECKS:
        check_sky(checks, sky, tally)


if __name__ == "__main__":
    main()
