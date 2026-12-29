"""Time each step of the first video's star count on the GPU, one at a time.

    python3 steps.py

It uses a made-up picture the size of the NASA photo, because the time depends on the size
of the picture and not on what is in it. The steps are the ones in find_stars() in stars.py.
"""
import time

import cupy
from cupyx.scipy import ndimage

SHAPE = (11299, 22703)          # rows, columns
REPEATS = 5
card = cupy.cuda.Device()


def timed(work):
    """Milliseconds for one run, waiting for the card before each clock reading."""
    card.synchronize()
    start = time.perf_counter()
    result = work()
    card.synchronize()
    return (time.perf_counter() - start) * 1000, result


def report(name, work):
    """Run once off the clock, then print the middle of five timed runs."""
    result = timed(work)[1]
    times = []
    for _ in range(REPEATS):
        del result
        milliseconds, result = timed(work)
        times.append(milliseconds)
    middle = sorted(times)[REPEATS // 2]
    print(f"{name:<34} {middle:>7.1f} ms", flush=True)
    return middle, result


def count(image):
    """The whole count, exactly as stars.py does it."""
    sharp = ndimage.gaussian_filter(image, 1)
    glow = ndimage.gaussian_filter(image, 4)
    sharp -= glow
    brightest_nearby = ndimage.maximum_filter(sharp, size=5)
    return int(((sharp == brightest_nearby) & (sharp > 6)).sum())


def main():
    count(cupy.zeros((64, 64), dtype=cupy.float32))     # builds the GPU code, like stars.py does
    cupy.random.seed(1)
    image = cupy.random.random(SHAPE, dtype=cupy.float32) * 255
    cupy.get_default_memory_pool().free_all_blocks()

    print(f"{'whole count, first run':<34} {timed(lambda: count(image))[0]:>7.1f} ms")
    whole, _ = report("whole count, repeated", lambda: count(image))
    print()

    steps = []

    def step(name, work):
        milliseconds, result = report(name, work)
        steps.append(milliseconds)
        return result

    down = step("small blur, down (9 sums)", lambda: ndimage.gaussian_filter1d(image, 1, axis=0))
    sharp = step("small blur, across (9 sums)", lambda: ndimage.gaussian_filter1d(down, 1, axis=1))
    down = step("big blur, down (33 sums)", lambda: ndimage.gaussian_filter1d(image, 4, axis=0))
    glow = step("big blur, across (33 sums)", lambda: ndimage.gaussian_filter1d(down, 4, axis=1))
    sharp = step("subtract the glow", lambda: sharp - glow)
    del glow
    down = step("brightest nearby, down", lambda: ndimage.maximum_filter1d(sharp, 5, axis=0))
    nearby = step("brightest nearby, across", lambda: ndimage.maximum_filter1d(down, 5, axis=1))
    del down
    is_star = step("compare", lambda: (sharp == nearby) & (sharp > 6))
    step("add up", lambda: int(is_star.sum()))
    print(f"{'steps added together':<34} {sum(steps):>7.1f} ms  (whole count: {whole:.1f} ms)")


if __name__ == "__main__":
    main()
