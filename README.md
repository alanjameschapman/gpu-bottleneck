# The GPU's hidden bottleneck

A GPU has thousands of cores, so why isn't it thousands of times faster than a CPU? This script finds out by doing more and more work on the same data and watching the clock. It is the script from the KodeKloud video "The GPU's Hidden Bottleneck".

It makes a pretend night sky in the GPU's memory: 257 million spots, each one either a star or empty. Then it asks the GPU to do 1 sum on every spot, then 2, then 4, and so on up to 1,024.

- **While the time stays nearly flat,** the extra work is almost free. The cores were waiting for something else.
- **Once the time climbs,** the cores are the slow part.

## What you need

- A Linux machine with an NVIDIA GPU, its driver installed, and about 4 GB of free GPU memory. On KodeKloud, create a KodeBox server from the **AI on GPU** template.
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

5. Look at a corner of the sky. A `+` is a star and a space is empty sky.

   ```bash
   python3 dial.py --sky
   ```

6. Turn the dial.

   ```bash
   python3 dial.py
   ```

## Reading the results

Each row is one setting of the dial.

| Column | What it means |
| --- | --- |
| `sums per spot` | How many sums the GPU did on each of the 257 million spots. One sum is a multiply and an add |
| `time` | How long that took. Each setting runs five times, and this is the middle one |
| `stars` | How many stars are left at the end. It should be the same on every row, which shows the sums didn't spoil the sky |

Under the table is the same thing as a plot: time up the side, sums per spot along the bottom. Look for where it starts to climb.

The timer covers the sums only. Making the sky, and building the GPU code for each setting, happen off the clock.

## What to expect

These are the results from a KodeBox server with one Tesla T4. Yours will differ slightly.

| Sums per spot | Time |
| --- | --- |
| 1 | 8.1 ms |
| 2 | 8.8 ms |
| 4 | 8.9 ms |
| 8 | 9.1 ms |
| 16 | 9.6 ms |
| 32 | 11.5 ms |
| 64 | 14.3 ms |
| 128 | 19.4 ms |
| 256 | 24.9 ms |
| 512 | 36.0 ms |
| 1,024 | 66.7 ms |

At 1 sum per spot, the card is moving about 250 GB a second in and out of its memory. NVIDIA lists 320 GB a second as the most it can do, so the memory is close to flat out while the cores do under 1% of the sums they could. At 1,024 sums per spot it is the other way round: the cores are at about 97% of their listed speed, and the memory at about 10%.

## When you finish

If you used a cloud server, delete it, or stop it, so it does not keep using credits.
