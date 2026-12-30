# The GPU's hidden bottleneck

A GPU has thousands of cores, but adding more of them doesn't always make a job faster. This script shows you where the extra speed goes. It is the script from the KodeKloud video "The GPU's Hidden Bottleneck".

It makes a pretend night sky in the GPU's memory, with 257 million spots that are each either a star or empty. A GPU's cores are laid out in groups. A Tesla T4 has 40 groups of 64 cores, which makes 2,560. The script shows you a strip of that sky, then counts the stars with 1 of those groups, then 2, and so on up to all 40, and plots how long each count took.

## What you need

- A Linux machine with an NVIDIA GPU, its driver installed, and about 4 GB of free GPU memory. The script is written for a Tesla T4. On KodeKloud, create a KodeBox server from the **AI on GPU** template.
- Python 3 and git, which that template already has.

## Steps

Run these in the terminal, in order.

1. Clone this repo and go into its folder. Copy the address from the green **Code** button above.

   ```bash
   git clone <address of this repo>
   cd <folder it creates>
   ```

2. Create a virtual environment for the Python libraries and switch it on. Your prompt then starts with `(venv)`.

   ```bash
   python3 -m venv ~/venv && source ~/venv/bin/activate
   ```

3. Install the library. This takes a few minutes.

   ```bash
   pip install -r requirements.txt
   ```

4. Check the machine can see its GPU.

   ```bash
   nvidia-smi
   ```

5. Show a strip of the sky, count the whole sky with more and more groups of cores, and plot the times. A `+` in the sky is a star and a space is empty sky. This takes about half a minute.

   ```bash
   python3 count.py
   ```

To fill the whole screen with sky instead, run `python3 count.py --sky`.

## What to expect

The plot has the number of groups along the bottom and the time in milliseconds up the side, with one `+` for each count. The time is written in wherever the number of groups doubles. Under the plot, a table has a row for each doubling. Predicted is half the time in the row above. These are the results from a KodeBox server with one Tesla T4. Yours will differ slightly.

| Groups | Predicted | Actual | Slower by |
| --- | --- | --- | --- |
| 1 | | 87.7 ms | |
| 2 | 43.9 ms | 44.6 ms | 2% |
| 4 | 22.3 ms | 23.1 ms | 4% |
| 8 | 11.6 ms | 12.3 ms | 6% |
| 16 | 6.2 ms | 7.1 ms | 15% |
| 32 | 3.6 ms | 5.1 ms | 44% |

Doubling the groups should halve the time. At first it nearly does, but every doubling buys less than the one before. All 40 groups take 4.9 ms. If the cores were all that mattered, 87.7 ms shared between 40 groups would be 2.2 ms.

The gap is the bottleneck. The cores don't hold the sky: it sits in the GPU's memory, the VRAM, and every spot has to be fetched before a core can check it. How fast the sky can come out of that memory is called the memory bandwidth. A T4's datasheet puts it at 300 GB a second, and the sky is about 1 GB, so no count can take less than about 3 ms. Once there are enough cores asking, the rest wait.

Each count is timed seven times, and the plot shows the middle one. Making the sky happens off the clock.

## On a different GPU

The script reads the number of groups from the GPU, so it works on other NVIDIA GPUs too. But it assumes each group has 64 cores, as on a T4. If your GPU's groups are a different size, change `CORES_PER_GROUP` at the top of `count.py` so the label under the plot is right.

## When you finish

If you used a cloud server, delete it, or stop it, so it does not keep using credits.
