# Quantum double well
**Diego Alejandro Valera Contreras**

An interactive Streamlit adaptation of `double_well_tunneling.ipynb`. It uses exact piecewise wave functions and numerical root finding for the two lowest energy eigenvalues. Numerical quadrature normalizes the analytical functions. No finite-difference Hamiltonian is used.

## Run locally

Use Python 3.10 or later. Extract the ZIP, open a terminal in the extracted `double_well_streamlit` directory, and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser should open automatically, usually at http://localhost:8501. If it does not, open that URL manually. Stop the local server with Ctrl+C in the terminal.

## Interface

- Adjust the barrier height V0 (0–20) and half-width a (0.10–2.00) in the sidebar. The full barrier width is 2a. The individual well width b, mass m and reduced Planck constant hbar are fixed at 1 in consistent dimensionless units, as in the original notebook.
- Stationary eigenstates: potential, infinite walls, symmetric and antisymmetric wave functions, both energies, energy splitting, and matching/normalization checks.
- Time evolution: localized R/L states, initial state selection, probability oscillations, optional spatial probabilities, a time inspection slider, probability density, and a play/pause animation for one period. The animation playback speed is illustrative, not physical time.
- State occupations P_R and P_L are projections; spatial probabilities in the two halves need not be identical to them.

The solver supports energies below, equal to, and above the barrier, with a warning if the splitting becomes numerically unresolved. At V0=0, the highlighted central region is simply a geometric interval, not a raised barrier.

## Validation

The numerical solver was checked at 45 combinations of a and V0, including the zero-barrier analytic limit, parity, normalization, boundary conditions, matching residuals and conservation of time-dependent probability. All five Plotly figures were constructed and serialized successfully. Streamlit itself was not installed in the execution environment, so the running Streamlit page was not browser-tested there.

## Optional public deployment

Place `app.py` and `requirements.txt` in a GitHub repository, then select `app.py` as the entry point in Streamlit Community Cloud. This download is a local app project, not an already deployed public website.
