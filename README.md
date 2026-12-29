# The GPU's hidden bottleneck

A GPU has thousands of cores, so why isn't it thousands of times faster than a CPU? This script finds out by giving every number more work and watching the clock. It is the script from the KodeKloud video "The GPU's Hidden Bottleneck".

It makes a pretend night sky in the GPU's memory: 257 million numbers, where 1 is a star and 0 is empty space. Then it asks the GPU to do 1 sum on every number, then 2, then 4, and so on up to 1,024.

- **While the time stays flat,** the extra work is free. The cores were waiting for something else.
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

5. Look at a corner of the sky, as the GPU sees it: 1s and 0s.

   ```bash
   python dial.py --numbers
   ```

6. Look at the same corner again, with `+` for a star and a space for empty sky.

   ```bash
   python dial.py --sky
   ```

7. Turn the dial.

   ```bash
   python dial.py
   ```

## Reading the results

Each row is one setting of the dial.

| Column | What it means |
| --- | --- |
| `sums per number` | How many sums the GPU did on each of the 257 million numbers. One sum is a multiply and an add |
| `time` | How long that took. Each setting runs five times, and this is the middle one |
| `stars` | How many stars are left at the end. It should be the same on every row, which shows the sums didn't spoil the sky |

Look for the row where the time starts to climb.

The timer covers the sums only. Making the sky, and building the GPU code for each setting, happen off the clock.

## When you finish

If you used a cloud server, delete it, or stop it, so it does not keep using credits.
