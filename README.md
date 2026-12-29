# PhaseCheck: Finding Hidden Errors in Quantum Circuits

This repository contains a web app that shows how a quantum circuit can have an error and still give the expected measurement results. For a chosen circuit and error, the app shows:

- which measurement settings can see the error;
- which settings are blind to it, no matter how many shots are used; and
- what a statistical test finds in the measured counts.

PhaseCheck was submitted to the [Qollab x IonQ Hackathon 2026](https://qollab.xyz/explore/hackathon-2026/acenet). The judged version is on [Qollab](https://qollab.xyz/u/MUmairAB/phasecheck-which-errors-can-yo).

## Demo video

Click the picture to watch the video on [YouTube](https://youtu.be/fjNG-mxLkMg).

[![Watch the PhaseCheck demo on YouTube](figures/demo_video.jpg)](https://youtu.be/fjNG-mxLkMg)

## 1. Problem

A quantum circuit is usually tested by measuring its output many times and comparing the counts with the expected ones. However, one measurement setting shows only a part of the quantum state. An error in the phase of a qubit does not change the counts in the Z basis, so the test passes even though the state is wrong.

The figure shows two Bell states that differ only by a phase flip. Measured in Z, they look the same. Measured in X, they give completely different outcomes. More shots in Z would not help, because the two distributions are identical.

![Exact outcomes of a Bell state with and without a phase flip](figures/same_histogram.png)

## 2. Method

1. **Reference circuit**: the user selects a Bell pair or a linear cluster state with 3, 4, or 5 qubits.
2. **Known edit** (`app/phasecheck/coverage.py`): we change one gate of the circuit. Either a gate is deleted, or a Z gate is added, which flips the phase.
3. **Coverage**: for every edit and every measurement setting, we calculate the exact outcome probabilities with and without the edit. A setting can see the edit only if the probabilities differ.
4. **Better settings**: we add two settings that measure the stabilizers of the cluster state. A stabilizer is a combined measurement whose result is always the same for the correct state, so a phase flip changes it.
5. **Sampled check** (`app/phasecheck/statistics.py`): the app runs the circuits on Qiskit's local simulator and compares the counts with the expected values. It uses exact binomial tests with a Bonferroni correction at α = 0.05.

A setting is written as one letter per qubit. For example, ZXZX measures the qubits in Z, X, Z, and X.

## 3. Results

These results are for the four-qubit cluster state, which has 17 possible single-gate edits. The sampled check uses a phase flip on qubit 1, with 1,024 shots for each of 15 circuits.

| Settings | Edits that can be seen | Result of the sampled check |
| --- | --- | --- |
| Fixed four: ZZZZ, XXXX, YYYY, XYXY | 7 of 17 | No discrepancy detected (60 tests) |
| Fixed four and the stabilizers XZXZ, ZXZX | 17 of 17 | Discrepancy detected (90 tests, 2 rejected) |

### The blind spot

With the fixed four settings, every outcome has a probability of 1/16, with or without the phase flip. With the stabilizer setting ZXZX, the two circuits have no outcome in common.

![Exact outcomes for the four fixed settings and for ZXZX](figures/blind_spot.png)

### Coverage of all edits

Each row is one edit and each column is one setting. The fixed four settings see all 7 deleted gates, but none of the 10 added phase flips. The two stabilizer settings see all 17 edits.

![Which edits each measurement setting can see](figures/coverage_map.png)

### Sampled check in the app

The app guides the user through five steps: State, Known edit, Blind spot, Reveal, and Check. The last step runs the circuits and compares both groups of settings. The result can be downloaded as a ZIP file.

![The last step of the app, with the results of both groups of settings](figures/sampled_check.png)

## 4. Limitations

- A check without a discrepancy does not prove that the circuit is correct.
- The coverage is exact only for the listed edits, which change a single gate. Other errors can still be missed.
- All results come from ideal simulation without noise. The app was tested with Qiskit's local simulator, not with IonQ hardware.
- The coverage needs the full quantum state, so this approach works only for small circuits.
- Measuring stabilizers is an established method. The app shows its effect and does not claim a quantum advantage.

## 5. Repository structure

```text
run_app.py               Starts the app on your computer
app/                     Web page and the Python code behind it
app/phasecheck/          Edits, coverage, measurement settings, and statistical tests
app/measurement_lesson/  Exact values and figures for the guided steps
tests/                   Checks of the Python code, the local server, and the page
figures/                 Figures in this README
```

## 6. Setup

Python 3.12 or newer is recommended.

```bash
git clone https://github.com/MUmairAB/PhaseCheck-Finding-Hidden-Errors-in-Quantum-Circuits.git
cd PhaseCheck-Finding-Hidden-Errors-in-Quantum-Circuits
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 7. Running the code

Start the app and open http://127.0.0.1:8000 in the browser:

```bash
python run_app.py
```

Run the tests. The page tests need [Node.js](https://nodejs.org/) 20 or newer:

```bash
python -m pytest
node --test tests/web/ui.test.mjs
```

## 8. References

- Tóth and Gühne, *Detecting Genuine Multipartite Entanglement with Two Local Measurements*, Phys. Rev. Lett. 94, 060501 (2005), [arXiv:quant-ph/0405165](https://arxiv.org/abs/quant-ph/0405165)
- Huang and Martonosi, *Statistical Assertions for Validating Patterns and Finding Bugs in Quantum Programs*, ISCA 2019, [arXiv:1905.09721](https://arxiv.org/abs/1905.09721)
- Pontolillo, Mousavi, and Grzesiuk, *QuCheck: A Property-based Testing Framework for Quantum Programs in Qiskit*, 2025, [arXiv:2503.22641](https://arxiv.org/abs/2503.22641)

## 9. License

[MIT](LICENSE)
