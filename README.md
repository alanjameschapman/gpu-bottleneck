# The GPU's hidden bottleneck

A GPU has thousands of cores, but adding more of them doesn't always make a job faster. This script shows you where the extra speed goes. It is the script from the KodeKloud video "The GPU's Hidden Bottleneck".

It makes a pretend night sky in the GPU's memory, with 257 million spots that are each either a star or empty. Then it counts the stars with 512 of the GPU's cores, then 1,024, and so on up to all of them, and times each count.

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

5. Look at a corner of the sky. A `+` is a star and a space is empty sky.

   ```bash
   python3 count.py --sky
   ```

6. Count the stars with more and more cores.

   ```bash
   python3 count.py
   ```

## What to expect

The plot has the number of cores along the bottom and the time up the side. These are the results from a KodeBox server with one Tesla T4. Yours will differ slightly.

| Cores | If the cores were all that mattered | Real time |
| --- | --- | --- |
| 512 | 12.3 ms | 12.3 ms |
| 1,024 | 6.2 ms | 7.1 ms |
| 1,536 | 4.1 ms | 5.6 ms |
| 2,048 | 3.1 ms | 5.1 ms |
| 2,560 | 2.5 ms | 4.9 ms |

Five times the cores should take a fifth of the time. It takes about twice as long as that.

The gap is the bottleneck. The cores don't hold the sky: it sits in the card's memory, and every spot has to be fetched before a core can check it. The memory can only hand out so much each second, so once there are enough cores asking, the rest wait.

Each count is timed nine times, and the plot shows the middle one. Making the sky happens off the clock.

## On a different card

The script assumes that cores come in groups of 64, as they do on a T4. On another card the times are still real, but the core counts on the plot may be wrong. Check your card's group size and change `CORES_PER_GROUP` at the top of `count.py`.

## When you finish

If you used a cloud server, delete it, or stop it, so it does not keep using credits.
