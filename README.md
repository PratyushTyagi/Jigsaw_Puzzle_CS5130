# Jigsaw Puzzle Solver: Edge Scorers vs. Search

**CS 5130 · Final Project · Northeastern University · December 2026**
Pei-He Liu · Nitin Bhimineni · Pratyush Tyagi · Yuantao Hao

<p align="center">
  <img src="docs/images/banner_solved_rocket.jpg" width="320" alt="A 300-piece puzzle of a rocket on its launch pad, reassembled by the solver">
</p>

This project reassembles square-grid jigsaw puzzles from cut-out pieces. Every piece has an unknown position and one of four rotations, so a single 300-piece (15×20) puzzle has 300! × 4³⁰⁰ ≈ 10⁷⁹⁵ possible arrangements. We split the problem into two independent parts and compare options for each:

- an **edge scorer**, which says how well one side of a piece fits against a side of another piece, and
- a **search strategy**, which uses those scores to place every piece.

Any scorer plugs into any search, so the system can answer a simple question: **does accuracy depend more on how you score edges or on how you search?** On 44 synthetic test puzzles, the answer is the scorer. The gradient scorer beats the colour baseline by about 20 points at 300 pieces, while greedy search, simulated annealing and a genetic algorithm stay within 1 point of each other.

---

## Contents

- [Quick start](#quick-start)
- [Dataset](#dataset)
- [System architecture](#system-architecture)
- [Methods](#methods)
- [Results](#results)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Solving a photo](#solving-a-photo)
- [Project structure](#project-structure)
- [Engineering notes](#engineering-notes)
- [Limitations and next steps](#limitations-and-next-steps)

---

## Quick start

Requires Python 3. All commands run from the repository root.

```bash
git clone https://github.com/PratyushTyagi/Jigsaw_Puzzle_CS5130.git
cd Jigsaw_Puzzle_CS5130

# isolated environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# end-to-end check, about 2 minutes, no downloads
python smoke_test.py               # ends with "smoke test passed"
```

The smoke test builds small puzzles from scikit-image's built-in images, checks that the true solution scores 100% on both metrics, runs every scorer against every search, and finally runs the photo-extraction path. If it passes, the whole pipeline works on your machine.

To try the solver on the bundled sample puzzles:

```bash
python evaluate.py --data dataset --searches greedy_reading,genetic \
                   --scorers gradient --sizes 3x3,6x6 --out results/demo.csv
```

The learned scorer is optional and is the only part that needs PyTorch:

```bash
pip install -r requirements-learned.txt
python person4_anneal_learned.py --train --data dataset     # writes learned_head.pt (GPU recommended)
```

---

## Dataset

Puzzles are synthetic. `generate.py` cuts real photos into a grid of pieces with random circular tabs and blanks, then turns each piece by a random multiple of 90°. Each puzzle comes in two variants:

| Clean | Effects (blur, shadows, uneven lighting) |
|:---:|:---:|
| <img src="docs/images/scene_clean.jpg" width="380" alt="Clean scene"> | <img src="docs/images/scene_effects.jpg" width="380" alt="Effects scene"> |

The train/test split is made **by source image** (30% test), so the learned scorer never sees a test image during training. The results below use 44 test puzzles from 6 source images:

| Size | 3×3 | 4×4 | 6×6 | 10×10 | 15×20 |
|---|---:|---:|---:|---:|---:|
| Pieces | 9 | 16 | 36 | 100 | 300 |
| Test puzzles | 4 | 4 | 12 | 12 | 12 |

The repository ships a small sample in `dataset/` (14 puzzles from the `astronaut` and `coffee` images, 3×3 to 10×10) so the code runs straight after cloning. Each puzzle folder holds:

| File | Contents |
|---|---|
| `scene.png` | the scattered, rotated pieces on a background |
| `meta.json` | grid size, variant, effects applied, split, image texture score |
| `gt.json` | ground truth: correct cell and turn for every piece |
| `oracle.pkl` | the pieces already cut out and straightened |

To build the full set, put source images in `source_images/` and run:

```bash
python generate.py --images source_images --out dataset \
                   --sizes 3x3,4x4,6x6,10x10,15x20 --variants clean,effects
```

Re-running skips puzzles that already exist.

| Scrambled 15×20 | Solved |
|:---:|:---:|
| <img src="docs/images/scrambled_15x20.jpg" width="380" alt="Scrambled 300-piece puzzle"> | <img src="docs/images/solved_15x20.jpg" width="380" alt="Solved 300-piece puzzle"> |

---

## System architecture

```mermaid
flowchart LR
    A["<b>Pieces</b><br/>cut out and straightened<br/><i>extract.py / oracle</i>"] --> B["<b>Side features</b><br/>tab / blank / flat,<br/>outline, Lab colour strip<br/><i>features.py</i>"]
    B --> C["<b>Edge scorer</b><br/>colour · gradient ·<br/>shape · learned"]
    C --> D["<b>Cost table</b><br/>C[i,a,j,b]: shape rule,<br/>symmetric, median 1<br/><i>common.py</i>"]
    D --> E["<b>Search</b><br/>brute · CSP · greedy ×2 ·<br/>annealing · genetic"]
    E --> F["<b>Evaluate</b><br/>neighbor + direct accuracy,<br/>nodes, runtime, memory<br/><i>evaluate.py</i>"]
```

The design rests on two small interfaces, both defined in `common.py`:

- **A scorer** is `scorer(pieces) -> N×4×N×4 array` of raw costs. `build_cost_table` then applies the shape rule (a tab must meet a blank, flat sides never touch), makes the table symmetric, and normalizes it so a typical cost is 1.
- **A search** is `solve(puzzle, C, time_limit, seed)` and returns `{"grid", "nodes", "timed_out"}`.

Every search asks for legal moves through the same `candidate_costs` function, so "legal placement" means exactly the same thing in every method. A placement is `(piece_id, r)`: the piece turned `r × 90°` clockwise. Sides are numbered `TOP=0, RIGHT=1, BOTTOM=2, LEFT=3`.

The pipeline runs in two modes. **Oracle** mode starts from pieces that are already cut out and straightened, which isolates scoring and search; all results below use it. **Full** mode starts from a photo and finds, segments and straightens the pieces first (`extract.py`).

---

## Methods

### Edge scorers: how well two sides fit

| Scorer | File | Idea |
|---|---|---|
| **Colour** (baseline) | `person1_brute_color.py` | Squared Lab colour difference along the two touching pixel rows. |
| **Gradient (MGC)** ★ best | `person2_greedy_gradient.py` | Simplified version of Gallagher's Mahalanobis Gradient Compatibility. Learns how colour changes approaching each edge; if the picture continues across the seam, the change across it should look the same. Cost is a Mahalanobis distance. |
| **Shape** | `person3_csp_shape.py` | Flips one side's outline onto the other and measures the gap, plus the difference in side length. Uses no colour, so it should help on flat sky or water. |
| **Learned** | `person4_anneal_learned.py` | Crops a band along each side, embeds it with a frozen ImageNet ResNet-18, and a small MLP predicts whether two sides match. Cost = −log P(match). |

### Search strategies: how pieces get placed

| Search | File | Idea |
|---|---|---|
| **Brute force** | `person1_brute_color.py` | Tries every assembly and keeps the cheapest. Exact; finishes 3×3 only. |
| **CSP** | `person3_csp_shape.py` | Branch and bound with forward checking, most-constrained cell first, cheapest candidate first. Exact when it finishes; practical for small puzzles. |
| **Greedy, reading order** | `person2_greedy_gradient.py` | Cheapest legal piece per cell, left to right, top to bottom; tried from each corner, best result kept. |
| **Greedy, confident first** | `person2_greedy_gradient.py` | Grows outward, always filling the empty cell it is most sure of (simplified from Pomeranz et al.). |
| **Simulated annealing** | `person4_anneal_learned.py` | Starts from greedy. Swaps two pieces of the same kind or rotates one; accepts worse moves with probability exp(−Δ/T). |
| **Genetic algorithm** | `person4_anneal_learned.py` | Starts from greedy. Population of 60 (greedy, 19 mutated copies, 40 random). Region crossover copies a rectangle from one parent and fills the rest from the other, then greedily; plus mutation, tournament selection and 4 elites. Stops after 80 generations without improvement. |

Annealing and the GA both minimize the same **energy**: the total edge cost of an assembly.

### Metrics

- **Neighbor accuracy**: the share of true neighbor pairs that touch, on the correct sides, in the solution. It rewards correct local blocks even when they sit in the wrong place.
- **Direct accuracy**: the share of pieces in exactly the right cell and turn (within 10°). Stricter: a correct block in the wrong place scores zero.

A solution that is correct but rotated as a whole counts as correct.

---

## Results

**Setup:** 264 runs = 44 test puzzles × 3 searches (greedy, annealing, GA) × 2 scorers (gradient, colour). Oracle pieces, 30 s limit per run, seed 0, means per size. Six runs shared the CPU, so absolute runtimes are inflated; compare methods, not times. The shape and learned scorers are implemented but not yet part of this grid.

### 1. The scorer matters: gradient wins by about 20 points

<p align="center">
  <img src="docs/images/chart_scorer_accuracy.png" width="620" alt="Bar chart of neighbor accuracy for gradient and colour scorers by puzzle size">
</p>

Both scorers are perfect up to 4×4 and tie at 6×6. The gap opens as puzzles grow: at 15×20 the gradient scorer reaches **66.8% neighbor accuracy vs. 46.3%** (+20.5 pts) and **59.6% direct accuracy vs. 38.3%** (+21.3 pts).

| Colour scorer: 17% neighbor | Gradient scorer: 59% neighbor |
|:---:|:---:|
| <img src="docs/images/result_color_15x20.jpg" width="380" alt="Colour scorer result"> | <img src="docs/images/result_gradient_15x20.jpg" width="380" alt="Gradient scorer result"> |

Gradient keeps the rocket and towers together; colour alone is confused by the flat sky. *(One illustrative 15×20 greedy run, not one of the 44 test puzzles. The gradient result is upside down, which still counts as correct.)*

### 2. The searches tie on accuracy; the GA is the cheaper refiner

| Size | Scorer | Neighbor: Greedy | Anneal. | GA | Direct: Greedy | Anneal. | GA |
|---|---|---:|---:|---:|---:|---:|---:|
| 6×6 | Gradient | 85.7 | 85.3 | **85.8** | 85.2 | **85.9** | 85.2 |
| | Colour | 85.1 | 85.3 | **85.6** | 86.1 | 85.6 | **86.6** |
| 10×10 | Gradient | **84.7** | 84.4 | 84.6 | **84.2** | 84.1 | 84.0 |
| | Colour | 76.3 | **76.6** | **76.6** | 76.2 | 76.0 | **76.8** |
| 15×20 | Gradient | **66.8** | **66.8** | 65.8 | **59.6** | **59.6** | 59.4 |
| | Colour | **46.3** | **46.3** | 45.5 | 38.3 | 38.3 | **38.4** |

*Accuracy in %. Bold = best of the three searches. 3×3 and 4×4 are 100% for every method and scorer.*

<p align="center">
  <img src="docs/images/chart_search_runtime.png" width="520" alt="Runtime per puzzle on a log scale for greedy, annealing and GA">
</p>

The largest gap between any two searches, at any size, for either scorer and metric, is **at most 1 point**. The GA is about **4× faster** than annealing at 10×10 (6.9 s vs. 30 s). Annealing hit the 30 s cap on every puzzle from 4×4 up; the GA never did.

### 3. Lower energy is not the same as more correct

Energy (lower is better) at 15×20 with the colour scorer; neighbor accuracy in brackets:

| Puzzle | True solution | Greedy | Annealing | GA |
|---|---:|---:|---:|---:|
| rocket | 106.9 | 367.4 (26%) | 367.4 (26%) | 331.6 (23%) |
| coffee (effects) | 23.8 | 240.3 (20%) | 240.3 (20%) | 189.9 (17%) |
| chelsea | 26.5 | 90.2 (88%) | 90.2 (88%) | 90.2 (88%) |

*An example from 3 puzzles, not a full result.*

The true solution always has the lowest energy, so the scorer is pointing the right way; the searches simply fail to reach it. The GA lowers energy where annealing gets stuck, but those arrangements are not more correct. Small swaps and rotations cannot move whole correct blocks into place.

### 4. One hard image

| Truth | Greedy result |
|:---:|:---:|
| <img src="docs/images/hubble_truth.jpg" width="260" alt="Hubble deep field, true image"> | <img src="docs/images/hubble_greedy.jpg" width="260" alt="Hubble deep field, greedy result"> |

The Hubble deep field scores only **6–18%** at every size. A nearly all-black starfield gives the scorers almost no edge signal. It is 1 of the 6 images and pulls the 6×6-and-up averages down.

### Takeaways

1. **The scorer sets the accuracy.** Gradient beats colour by about 20 points at 300 pieces; the choice of search moves it by 1 point at most.
2. **Lower energy ≠ more correct.** Annealing and the GA stay near the greedy start, while the true solution has far lower energy.
3. **The GA is the cheaper refiner.** About 4× faster than annealing at 10×10, and it never hit the time limit.

---

## Reproducing the experiments

`evaluate.py` writes one CSV row per (puzzle, search, scorer) with direct and neighbor accuracy, node expansions, runtime, cost-table time, peak memory, timeout and violations. It appends to an existing CSV, so runs can be split up and resumed.

**The 264-run grid behind the results** (needs the full dataset):

```bash
python evaluate.py --data dataset \
       --searches greedy_reading,anneal,genetic --scorers gradient,color \
       --sizes 3x3,4x4,6x6,10x10,15x20 --time-limit 30 --out results/main.csv

python plot_person4.py results/main.csv --out results/p4
# -> person4_accuracy.png, person4_cost.png, person4_summary.csv
```

**Predefined experiments:**

| Flag | Searches | Scorers | Sizes |
|---|---|---|---|
| `--exp E1` | all 6 | best (`gradient`) | 3×3 – 6×6 |
| `--exp E2` | greedy (reading) | all 4 | all |
| `--exp E3` | all 6 | best (`gradient`) | all |
| `--exp E4` | all 6 | all 4 | 3×3 – 6×6 |

E2 and E4 include the learned scorer and need `learned_head.pt` first.

**Useful options:** `--limit N` (puzzles per size, for a quick pass), `--time-limit S`, `--mode full` (pieces found from the photo instead of pre-cut), `--split train|test`.

---

## Solving a photo

```bash
python solve_photo.py path/to/photo.png --rows 4 --cols 4 \
       --search greedy_reading --scorer gradient --out out/
```

Leave out `--rows`/`--cols` and the grid size is estimated from the number of border pieces. Outputs in `out/`:

| File | Contents |
|---|---|
| `numbered.png` | the photo with a number on each detected piece |
| `solution_map.png` | the grid: which piece goes in each cell and how far to turn it |
| `solution.json` | one record per piece (1-based) |
| `assembled.png` | the pieces put together, for checking |

Photos work best with pieces face-up, not touching, on a plain background. See `GUIDE.md` for labeling real photos so they can be evaluated.

---

## Project structure

```
Jigsaw_Puzzle_CS5130/
├── common.py                   # Piece/Puzzle types, rotation rule, candidate_costs, energy, build_cost_table
├── features.py                 # cut-out piece -> side types, outlines, Lab colour strips
├── generate.py                 # synthetic puzzle generator; save/load puzzle folders
├── extract.py                  # find, segment and straighten pieces in a photo
├── person1_brute_color.py      # brute force search  + colour scorer
├── person2_greedy_gradient.py  # greedy searches (2) + gradient scorer
├── person3_csp_shape.py        # CSP search          + shape scorer
├── person4_anneal_learned.py   # annealing + genetic algorithm + learned scorer (and its training)
├── evaluate.py                 # metrics and experiment runner (E1–E4) -> CSV
├── plot_person4.py             # charts from evaluate.py CSVs
├── solve_photo.py              # photo in -> numbered.png, solution_map.png, solution.json
├── smoke_test.py               # end-to-end check (~2 min)
├── dataset/                    # sample puzzles (14)
├── source_images/              # sample source images
├── docs/images/                # figures used in this README
├── requirements.txt            # core dependencies
├── requirements-learned.txt    # + PyTorch, for the learned scorer only
└── GUIDE.md                    # team guide: conventions and per-person tasks
```

Each `personN_*.py` file holds one team member's search strategy and edge scorer. The shared modules (`common`, `features`, `generate`, `extract`, `evaluate`) are used by all of them.

---

## Engineering notes

- **Separation of concerns.** Scorers, searches, feature extraction, data generation and evaluation live in separate modules connected by two narrow interfaces, so any of the 4 scorers runs with any of the 6 searches with no glue code.
- **One definition of a legal move.** All searches use `candidate_costs`, so constraint handling cannot drift between methods.
- **Fully automated.** Generation, evaluation and plotting are command-line scripts with no manual steps; the experiment runner writes results incrementally and resumes by appending.
- **Robustness.** Every search respects its time limit and returns its best assembly so far instead of failing (`timed_out` is recorded). Greedy places the cheapest piece even when no legal one exists and counts a `violation` rather than crashing. Photo extraction reports how many pieces it found (`n_found`).
- **Reproducibility.** Fixed seeds, a train/test split by source image, recorded runtime and peak memory per run, and a smoke test that asserts the ground truth scores 100%.
- **Environment isolation.** A virtual environment and separate requirement files; PyTorch is kept in a separate optional file so the core system installs without it.

---

## Limitations and next steps

- Run the shape and learned scorers through the same 264-run grid.
- Add block moves (shift a whole correct region) to annealing and the GA, since single swaps cannot fix misplaced blocks.
- Repeat with several seeds on an unshared CPU to get clean runtimes and error bars.
- Report averages with and without the Hubble image.
- Test on real photographs (`--mode full`).

## References

- A. C. Gallagher, "Jigsaw puzzles with pieces of unknown orientation," CVPR 2012 (MGC scorer).
- D. Pomeranz, M. Shemesh, O. Ben-Shahar, "A fully automated greedy square jigsaw puzzle solver," CVPR 2011 (confident-first placement).
