# Overnight training of the learned electronic step on the RTX 3090

Written 2026-12-27 for an agent on another computer who has not seen the session in which this was prepared. Everything needed for the SiH runs is in this repository, in FireCore and in the Slater-Koster tables; nothing has to be copied from the first computer.

## Goal and state
- Goal: geometry relaxation with ONE electronic step per geometry, faster than the shadow-potential method. No diagonalization, no inverse overlap. MD is only a proxy.
- Method: localized occupied orbitals C on limited supports. Each geometry: five-frame extrapolation, one push to orthogonality, one step `C += -M·Residual`. The network gives M.
- HCNO (mio-1-1) works in PyTorch, OpenCL and Rust. Two weight sets: cold start (`cold_only.pt`), then paths (`roll_800_J0_c0.2.pt`).
- SiH (pbc-0-3) is a PyTorch pilot: 51 training crystals up to 86 atoms, 4 minutes. Force error 0.001-0.004 eV/Å at 97-121 atoms, but 60 atoms per orbital.
- With 30 atoms per orbital (eps 1e-4) the error is 0.007-0.013, but the network was never trained there.
- So the main question for the night: how good can the step get at 30 atoms per orbital or fewer? That decides the speed.

## Read first
- `AGENTS.md`, then in `doc/prokop/tasts/Localized_Orbitals/`: `README.md`, `LABBOOK.md` E42, E44-E48, E50-E52, and `ML_Design.md`.
- Code in `scripts/LBO_ML/`: `train_sih.py` (start here), `train_path.py` (flow, loss, `Walker`), `train_cold.py`, `stencil.py` (network), `lo_torch.py`, `torch_dftb.py`.

## Setup (these commands were tested in a clean clone and give identical crystals; step 0 was run on the first computer only)
- `git pull` of `main`; FireCore, branch `prokop` (tested at `576c17e4`), Node 20.
- Slater-Koster tables `pbc-0-3` (Si, H). The default path in the scripts is that of the first computer: always set `SK_DIR`.
- Used: Python 3.10, PyTorch 2.7.1 (CUDA 12.6), numpy 2.2, scipy 1.13, pyopencl 2025.2 (`relax_cl.py` imports it).
- PyTorch stops itself below 2.5 GB of free main memory and needs 4 GB to start. One PyTorch process at a time.

```bash
cd scripts/LBO_ML
export SK_DIR=/path/to/slakos/pbc/pbc-0-3  FIRECORE=/path/to/FireCore
python3 theta14.py                                        # start numbers and the debug/omm_local directories
node gen_sih.mjs ../../debug/omm_local/sih/crystals.json   # 57 crystals, 1 refused (sphere3), seconds
python3 -u train_sih.py crystals                           # 78 crystals with defects, about 2 min
```

## Step 0: reproduce the pilot (minutes)

```bash
python3 -u train_sih.py refs P=6                           # 3.2 min on the GTX 1650
python3 -u train_sih.py train 0.8 six base=1 a=0.01        # baseline: 6 fitted numbers
python3 -u train_sih.py train 4 pilot                      # network
python3 -u train_sih.py test six pilot
EPS=1e-4 PARTS="small big" python3 -u train_sih.py test six pilot
```

- Expected: the numbers of E52 within about 20 %. Stop and find the reason if not.
- (`six` was fitted in E52 with charge factor 0.6, the default is now 0.4: small differences are normal.)
- On the GTX 1650: 68 ms per iteration, 0.57 GB at 3 × 79 or 6 × 62 atoms. Measure time and memory on the 3090 before choosing sizes.

## Step 1: code needed before a long run
- Checkpoints: `train` saves only at the end. Save every 10 minutes (weights, Adam state, iteration), add resume, and keep the best by validation.
- References: one file per batch, kept in main memory and sent to the GPU when used. Now one file holds everything on the GPU.
- `eps` as an argument of `refs`, so that the training supports can be 1e-4 and 3e-4, not only 1e-5.
- Four separate sets: training, validation (selects checkpoints), and two tests (unseen small, larger), looked at once at the end. The pilot printed its test crystals during training.
- Floor: force and density error of the exact localized orbitals cut to the same supports (`train_path.py make` does it for density). No training can be expected to go much below it.
- Charge factor drawn from 0.25-0.45 per path. Fixed 0.6 diverges above 95 atoms. The engines adapt it between 0.2 and 0.6.
- Overshoot penalty on large crystals too: the pilot reached 1.92 there, and above about 1.7 the five-frame history can become unstable.
- `test`: add a long path (200-400 geometries). Compute exact forces only at about 10 of them.
- Smoke test of 2 minutes, including stop and resume, before the night.

## Step 2: SiH data
- About 300 crystals of 20-200 atoms: more radii, shapes and seeds in `gen_sih.mjs`, and 1-3 defects per crystal in `bulk_defect`. Spheres above 7.5 Å need a larger `sphereNrep`.
- Hold out whole crystals together with all their defect variants. Otherwise the test contains near copies of the training.
- Test sizes 200-350 atoms, never trained on. Closed shell only, gap above 0.5 eV (checked by the script).
- Paths as now (0.005-0.04 Å per geometry, every fourth rough), plus rough steps up to 0.12 Å, because relaxations start with large steps.
- Batches of similar size. Memory grows about as batch × atoms².

## Step 3: runs of the night, in this order
- A. Six numbers alone at eps 1e-5, 1e-4, 3e-4, 10 minutes each. This is the baseline to beat.
- B. Main run: present network (width 32), eps 1e-4 and 3e-4 mixed, 3 hours.
- C. Same data and time, width 64, orbital part 16. Shows whether size is the limit. A gain counts only if it is worth slower kernels (`omm_learned.cl` has `NW 32`).
- D. Best of B and C with another seed, 1.5 hours. Differences smaller than between seeds mean nothing.
- E. If time is left: SiH cold start from bond orbitals. `train_cold.py` is written for HCNO and needs the silicon settings of `train_sih.py`.
- F. Lower priority, HCNO: one width-64 network for cold starts and paths together. At width 32 it failed 5 of 24 unseen cold starts, while the cold-start network failed none.
  This one needs files that are only on the first computer, in `debug/omm_local/npy/`: `molecules.npz`, `roll_800_J0_c0.2.pt`, `cold_only.pt`, `pool*.pt`, the reference paths and seven molecule folders. Skip it unless the user copied them.
- Stop a run early if validation has not improved for 45 minutes. In the pilot, 4 minutes were no better than 1.5.

## What counts as success
- Smooth steps, 200-350 atoms, about 30 atoms per orbital: force error below 0.005 eV/Å, or within 1.3 × the floor.
- At least 1.5 × better than the six numbers at the same supports, on rough steps too.
- All test paths of 200 geometries stable, overshoot below 1.6.
- If B and C both sit at the floor, more training is useless: report it, and the supports or the orbitals must change.
- If B is far above the floor and C is not, size is the limit. If both are far above, look at data, loss or inputs.

## Rules
- Allowed without asking: width, learning rate, data, loss weights. Ask the user first: new network inputs or outputs, message passing, inverse overlap, diagonalization in the flow.
- The one-minute limit of `AGENTS.md` is lifted by the user for these runs on the 3090 (overnight is fine). Run them with a log file and a time limit.
- Never report only averages: also the worst path, the failures and the floor.
- Results go to `LABBOOK.md` as E53 onward, with commands and seeds. Weights stay in `debug/`, never in git. Commit only when the user asks.
- Do not start OpenCL or Rust for silicon in this night. Those kernels contain carbon lengths (1.9, 2.6 and 4 Å; Si uses 2.8, 3.6 and 5.5).

## Afterwards
- If it succeeds: silicon lengths in the kernels, then speed against the shadow method on a crystal of 300 atoms or more, then real relaxations.
