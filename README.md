# Athena Glitch Review

**A local workflow for reviewing and repairing glitches in Athena X-ray absorption spectra.**

Open a legacy Demeter Athena project, inspect recurring candidate artifacts, and compare shape-preserving interpolation with masked autoencoder reconstruction. The desktop interface previews corrections in energy and k-space and exports the selected repair as an Athena project.

[Quick start](#quick-start) · [Method](#method) · [Local CAE training](#local-cae-training) · [Validation](#validation)

## Quick start

Use Python 3.11 or newer with Tk installed. From the project directory:

```sh
python -m pip install -r requirements.txt
python gui.py
```

On Windows, `Launch_GUI.bat` starts the interface after dependency installation.

1. Open a legacy Athena `.prj` containing absorption groups. Gzip-compressed and plain-text projects are supported.
2. Select a group and verify the comparison edge energy, E₀.
3. Select **Find recurring candidates**. Review the proposed energies against the measured trace and, where available, a blank, reference foil, or incident-beam scan.
4. Add approved intervals in raw acquisition eV. Select **Apply intervals and preview** before switching groups.
5. Choose **PCHIP** or **Masked CAE** and export a new `.prj`. Load compatible local CAE weights before selecting CAE.

## Method

| Step | Implementation | What to check |
| --- | --- | --- |
| Candidate detection | Compare each point with its energy-weighted linear prediction from adjacent points. Scale residuals using median absolute deviation and score neighboring residuals with Isolation Forest. Flag features that recur at closely matching energies across groups. | A recurrent feature can still be genuine spectral structure. Inspect the region and confirm repair intervals manually. |
| PCHIP reconstruction | Fill each approved interval using a shape-preserving cubic interpolant fitted to up to three measured anchors per side. | Inspect the reconstructed shape and both joins. Broad windows are weakly constrained. |
| Masked CAE reconstruction | Feed a 64-point absorption patch and its binary mask into a one-dimensional convolutional autoencoder. Two strided stages compress to a 16 × 2 bottleneck, followed by upsampling and convolutional reconstruction. | Use weights trained for the relevant edge and acquisition grid. The current implementation supports isolated masks of up to ten consecutive samples with adequate surrounding context. |
| Energy and k-space review | Overlay the original and repaired traces. The k-space preview uses Larch AUTOBK, a fixed comparison E₀ and the original normalization step per group. | Look for changes in EXAFS amplitude or phase after repair. Athena uses the processing parameters stored in the exported project. |

Repairs replace absorption values only inside approved masks. The exported project retains the original energy coordinates, group metadata, and measured values elsewhere. Candidate scoring leaves a guard band around E₀. Choose the narrowest defensible mask and review any reconstruction before using it for quantitative analysis.

## Local CAE training

Prepare a local `.npy` array with shape `(N, 64)` containing clean, contiguous absorption patches on the native acquisition grid. Keep entire scans separate across training and validation. Run:

```sh
python train_cae.py /path/to/clean_windows.npy /path/to/local_weights.npz
```

The trainer injects randomized unipolar and bipolar spikes, scales the input using unmasked values, and optimizes a mask-weighted Huber loss with a first-difference term. Load the resulting `.npz` with **Load local CAE weights**. Keep input scans, derived results, and trained weights outside the repository. Processing runs locally.

## Validation

- Inject synthetic glitches into held-out scans. Give both repair methods identical masks and report masked-region reconstruction error.
- Compare the resulting (k²χ(k)) traces with the original held-out measurements using fixed processing settings. Inspect the effect of mask width and location.
- Evaluate detection separately. Reconstruction with known masks measures repair quality. It cannot establish sensitivity or false-positive rates.
- Treat reconstructed points as estimates. For broad or ambiguous features, compare against independent measurements before assigning a physical origin.

## Source layout

| File | Purpose |
| --- | --- |
| [gui.py](gui.py) | Desktop project review, diagnostic overlays, and export |
| [athena_deglitch.py](athena_deglitch.py) | Athena project I/O, recurring-candidate detector, and PCHIP |
| [cae.py](cae.py) | Convolutional autoencoder and masked inference |
| [train_cae.py](train_cae.py) | Local training with synthetic corruption |
