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

The plot has the number of groups along the bottom and the time in milliseconds up the side, with one `+` for each count. These are the results from a KodeBox server with one Tesla T4. Yours will differ slightly.

| Groups | Cores | If the cores were all that mattered | Real time |
| --- | --- | --- | --- |
| 1 | 64 | 87.8 ms | 87.8 ms |
| 4 | 256 | 22.0 ms | 23.1 ms |
| 8 | 512 | 11.0 ms | 12.3 ms |
| 20 | 1,280 | 4.4 ms | 6.2 ms |
| 40 | 2,560 | 2.2 ms | 4.9 ms |

Forty times the groups should take a fortieth of the time. It takes more than twice as long as that, and the second 20 groups save only about a millisecond.

The gap is the bottleneck. The cores don't hold the sky: it sits in the card's memory, and every spot has to be fetched before a core can check it. The memory can only hand out so much each second, so once there are enough cores asking, the rest wait.

Each count is timed seven times, and the plot shows the middle one. Making the sky happens off the clock.

## On a different card

The script reads the number of groups from the card, so it works on other NVIDIA cards too. But it assumes each group has 64 cores, as on a T4. If your card's groups are a different size, change `CORES_PER_GROUP` at the top of `count.py` so the label under the plot is right.

## When you finish

If you used a cloud server, delete it, or stop it, so it does not keep using credits.
