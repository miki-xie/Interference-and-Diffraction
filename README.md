# Measuring slit geometry with laser diffraction

How much can a light pattern tell us about the aperture that produced it? This project estimates slit width and separation from six detector scans recorded with a 650 nm laser. It compares two approaches using the same measurements — reading fringe positions and fitting the full intensity profile.

[View the Python analysis](python.py) · NumPy · SciPy · Matplotlib

## Reading the pattern

A narrower slit produces a wider central diffraction peak. Adding a second slit creates fine interference fringes inside that broad envelope. The envelope minima constrain the slit width, while the spacing between bright fringes constrains the distance between the slits.

| Experiment | Nominal slit width (mm) | Nominal separation (mm) |
| --- | --- | --- |
| Single slit | 0.04, 0.08, 0.16 | — |
| Double slit | 0.04 | 0.25, 0.50 |
| Double slit | 0.08 | 0.25 |

## Fitting and uncertainty

The script uses `scipy.optimize.curve_fit` to fit a squared sinc profile for a single slit and a squared sinc envelope multiplied by a cosine-squared interference term for two slits. The fit also estimates the pattern centre, amplitude and background voltage.

The analysis estimates detector noise from background readings and propagates uncertainty in the slit-to-screen distance (0.325 ± 0.007 m). Each scan produces a fit plot and a residual plot. A repeating pattern in the residuals can reveal systematic deviations even when the fitted parameters have small formal uncertainties.

## Running the analysis

The raw scans are not included. The script expects six whitespace-delimited text files in the working directory. It skips two header lines and reads position in metres and detector voltage in volts from the first two columns. The filenames below preserve the original spelling.

```text
0.04signledata.txt
0.08singledata.txt
0.16signledata.txt
a=0.04d=0.25.txt
a=0.04d=0.5.txt
a=0.08d=0.25.txt
```

```bash
python -m pip install numpy scipy matplotlib
python python.py
```

For new scans, update the cursor positions, background windows and experimental geometry in the script before fitting.
