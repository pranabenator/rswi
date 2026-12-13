# RSWI v2.0 — Complete Reproducibility Guide, `README.md`, GitHub Workflow & LaTeX Patches

This document brings together everything needed to:
1. Update your LaTeX manuscript (`rswi_revised_2_0.tex`) with URLs for the live Streamlit demo, GitHub repository, Zenodo DOI placeholder, and complete Lean 4 installation and verification instructions.
2. Replace the minimal `README.md` inside `C:\slf3` with a complete, publication-ready project README.
3. Clean `C:\slf3` (removing the ~168 MB `.lake` cache and nested `.git`/`.github` folders) and push it cleanly into `https://github.com/pranabenator/rswi.git`.

---

## Part 1: Anchored Search-and-Replace Patches for `rswi_revised_2_0.tex`

> **Note on `.bib` (`verified_rswi_revised_2_0.bib`):** All bibliography entries in your current `.bib` file match the citations in `rswi_revised_2_0.tex` 1-to-1 with no missing or dangling keys. No `.bib` edits are required.

### Patch 1 — Pointer in Section 1 (Introduction) to Companion Code & Lean 4 Checks

* **Action:** `REPLACE`
* **Find:**
```latex
The RSWI packages these objects as a scenario probability and supplies a closed-form check for one illustrative distribution (\Cref{prop:closedform}).
```
* **Replace with:**
```latex
The RSWI packages these objects as a scenario probability and supplies a closed-form check for one illustrative distribution (\Cref{prop:closedform}). An interactive web laboratory, reproducible Python scripts, and standalone \texttt{Lean~4} checks for deterministic core properties are documented in \Cref{app:reproducibility}.
```

### Patch 2 — Expand Appendix A (`\label{app:reproducibility}`) with Demo/Repo URLs, Zenodo DOI Placeholder, and Full Lean 4 Instructions

* **Action:** `REPLACE`
* **Find:**
```latex
\paragraph{Archived release.} The version of the code used for this paper is archived as a tagged release at \url{10.5281/zenodo.24387685}.

\paragraph{Optional machine-checked verification.} Core deterministic shortfall non-negativity, zero-shortfall threshold equivalence, and runway horizon inequalities may be checked locally at zero cost using a standalone \texttt{Lean~4} file (\texttt{RSWI\_Formal.lean}) alongside the Python simulation scripts.
```
* **Replace with:**
```latex
\paragraph{Archived release.} A tagged archival snapshot of the code, test suite, and formal verification files is maintained on Zenodo at \texttt{10.5281/zenodo.[ZENODO\_DOI\_PLACEHOLDER]} (replace with the assigned release DOI once minted).

\paragraph{Online demo and source repository.} Readers can explore both experiments interactively in the browser via the Streamlit Community Cloud application at \url{https://rswidemo.streamlit.app/} (or at \url{https://rswi.streamlit.app/} if using the repository-named deployment), or clone/download the source code and Python test suite from \url{https://github.com/pranabenator/rswi}. To run the local Python validation suite from the repository root, execute \texttt{bash test\_rswi} (or \texttt{pytest -v test\_rswi\_v2\_0.py}).

\paragraph{Lean 4 formal verification and local execution.} Deterministic core properties of the model---including shortfall non-negativity, allocation and shortfall threshold/monotonicity relations, funded-runway horizon inequalities, and scaling identities---can be machine-checked locally using \texttt{Lean~4} (\texttt{RSWI\_Formal.lean} under \texttt{formal/slf3/}). Note that machine-checked proofs cover deterministic algebraic and ordering claims; scenario probability integrals, Monte Carlo sampling, and numerical quadrature are verified via Python.

To install \texttt{Lean~4}, download the formalization files, and run the verification locally:
\begin{enumerate}
  \item \textbf{Install \texttt{elan} and \texttt{Lean~4}:} Install \texttt{elan} (Lean's official version manager) from \url{https://lean-lang.org/lean4/doc/setup.html} following the instructions for your operating system (Windows, macOS, or Linux), and confirm \texttt{lean --version} works in your terminal.
  \item \textbf{Download or clone the files:} Clone \url{https://github.com/pranabenator/rswi.git} (or download the release archive from Zenodo once the DOI is published) and navigate to the formal verification folder (\texttt{formal/slf3/}).
  \item \textbf{Fetch cached dependencies and build:} From inside \texttt{formal/slf3/}, run:
  \begin{verbatim}
lake exe cache get
lake build
  \end{verbatim}
  (If running a standalone file with no external dependencies, \texttt{lean RSWI\_Formal.lean} checks it directly.) A clean exit status with zero errors and no \texttt{sorry} warnings confirms that all formalized statements type-check.
\end{enumerate}
```

---

## Part 2: Complete Replacement `README.md` for `C:\slf3` (`formal/slf3/README.md`)

Save the content below as `C:\slf3\README.md` (replacing the single-word `# slf3` file):

```markdown
# slf3 — Lean 4 Formalization for RSWI

This directory contains the Lean 4 formalization (`RSWI_Formal.lean`) supporting deterministic rationing, access-threshold, and funded-runway results for *When Does Relative Position Matter? A Rationing--Runway Model of Household Survival in Contracting Economies*.

## Contents
- `RSWI_Formal.lean` — Lean 4 definitions and theorems formalizing deterministic core properties of the model (shortfall non-negativity, allocation and shortfall threshold equivalences, funded-runway horizon inequalities, and rescaling invariance).
- `lean-toolchain` — Pinned Lean 4 toolchain version for this project (`leanprover/lean4:v4.36.0`).
- `lakefile.toml` / `lakefile.lean` and `lake-manifest.json` — Lake project configuration and dependency manifest.

## Prerequisites
1. Install **elan** (Lean's official toolchain version manager) following the setup guide at <https://lean-lang.org/lean4/doc/setup.html>.
2. Confirm Lean is available on your `PATH`:
   ```bash
   lean --version
   ```

## How to Check and Build
From this directory (`formal/slf3`), fetch cached prebuilt dependencies (when using `Mathlib`) and build the project targets:
```bash
lake exe cache get
lake build
```

Alternatively, if checking a standalone Lean file directly:
```bash
lean RSWI_Formal.lean
```

A clean exit status with zero errors and no `sorry` warnings confirms that the formalized statements type-check.

## Scope & Companion Resources
- **What is verified here:** Deterministic algebraic, threshold, monotonicity, and funded-runway relations in Lean 4. Scenario probability integrals, Monte Carlo simulations, and numerical quadrature are implemented and tested separately in Python.
- **Interactive web laboratory:** <https://rswidemo.streamlit.app/>
- **Source repository & Python test suite:** <https://github.com/pranabenator/rswi>
```

---

## Part 3: Step-by-Step Guide to Clean `C:\slf3` and Push to `pranabenator/rswi`

### What to Include vs. Exclude from `C:\slf3`
| Item in `C:\slf3` | Include in GitHub? | Reason |
| :--- | :--- | :--- |
| `RSWI_Formal.lean` (and `.lean` source files) | **Yes** | Core formal proof source code |
| `lean-toolchain`, `lakefile.toml` / `lakefile.lean`, `lake-manifest.json` | **Yes** | Pins exact Lean 4 & Mathlib versions for reproducible builds |
| `README.md` | **Yes** | Setup and build instructions for readers/reviewers |
| `.lake/` (`config` & `packages`, ~168 MB) | **No** | Local build/dependency cache; recreated automatically by `lake exe cache get` and `lake build` |
| `.git/` | **No** | Never nest a `.git` folder inside a subdirectory of another Git repo |
| `.github/` | **Only if needed** | Omit unless it contains active CI workflows specifically tailored for `pranabenator/rswi` |

### Step 1: Update `README.md` and Clean Build Artifacts in `C:\slf3`
Open **PowerShell** and run:
```powershell
cd C:\slf3
lake clean
```
*(Ensure you have already saved the updated `README.md` from Part 2 into `C:\slf3\README.md`.)*

### Step 2: Stage Only Clean Files Into `C:\slf3_clean`
In **PowerShell**, copy the clean source and configuration files into a temporary staging folder without `.lake`, `.git`, or `.github`:
```powershell
New-Item -ItemType Directory -Force -Path C:\slf3_clean | Out-Null
Get-ChildItem -Path C:\slf3 -Force | Where-Object { $_.Name -notin @('.lake', '.git', '.github') } | Copy-Item -Destination C:\slf3_clean -Recurse -Force
Get-ChildItem -Path C:\slf3_clean -Force
```
Verify that `C:\slf3_clean` is small (a few kilobytes/megabytes at most) and contains no `.lake` or `.git` folder.

### Step 3: Clone `pranabenator/rswi` and Copy `slf3_clean` into `formal/slf3`
Open **Git Bash** (or PowerShell with `git`):
```bash
git clone https://github.com/pranabenator/rswi.git ~/rswi_push
cd ~/rswi_push
git checkout main

mkdir -p formal/slf3
cp -r /c/slf3_clean/* formal/slf3/
```

### Step 4: Ensure `.gitignore` Excludes Lean & Python Build Caches
Inside `~/rswi_push`, verify or append the following entries to `.gitignore`:
```gitignore
.lake/
build/
__pycache__/
*.pyc
.pytest_cache/
```

### Step 5: Commit and Push to `origin main`
Check `git status` to verify only clean source files are staged, then commit and push:
```bash
cd ~/rswi_push
git status
git add -A
git commit -m "Add Lean 4 formalization (formal/slf3) and documentation"
git push origin main
```

### Step 6: Final Verification Checklist
1. Visit `https://github.com/pranabenator/rswi` in your browser and confirm `formal/slf3/` appears with `RSWI_Formal.lean`, `README.md`, `lean-toolchain`, `lakefile.*`, and `lake-manifest.json` (and **no** `.lake` folder).
2. Confirm `https://rswidemo.streamlit.app/` continues running normally (Streamlit ignores `formal/slf3/` and uses `requirements.txt`).
3. Recompile your `.tex` manuscript (`pdflatex -> bibtex -> pdflatex -> pdflatex`) after applying Patches 1 and 2 from Part 1.
4. Once you mint the Zenodo release from GitHub, replace `[ZENODO_DOI_PLACEHOLDER]` in `rswi_revised_2_0.tex` with the live Zenodo DOI.