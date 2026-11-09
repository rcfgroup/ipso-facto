# From the computer lab to the clinic: a packaging approach for algorithmic and AI-based clinical decision support tools

## What is this repository?
This repository contains prototype software we have named the **I**nnovative **P**ackaging **SO**lution **F**or **A**lgorithmic/AI-based **C**linical decision support **TO**ols (IPSO-FACTO).

The prototype software demonstrates the technical feasibility of shareable and re-usable **packages** for algorithmic and AI-based clinical decision support (AI-CDS) tools and is accompanied by a paper describing a packaging approach which is currently undergoing review.

A pre-print of this paper is currently available here:

![]

Conceptually a **package** bundles up everything that is needed to set up, evaluate and run an AI-CDS tool. Packages are based on the RO-Crate standard and include a manifest which refers to a workflow and different components including algorithmic/AI models, metadata about models, other information required for loading packages and other important elements. 

## Basic setup
This prototype tool is purely a demonstration of the feasibility of the packaging approach and therefore documentation is limited.

A basic overview is provided below, with Jupyter-based examples included in the ``examples`` directory.

As we are not expecting this prototype to be used as a library, the system is not provided as a pypi package, it has to be downloaded from github and installed. The tool requires at least Python 3.11.

We recommend using `uv` (https://docs.astral.sh/uv/) to manage and setup Python and virtual environments:

```
git clone https://github.com/rcfgroup/ipso-facto ipso-facto
cd ipso-facto
uv venv .venv
uv pip install .
source .venv/bin/activate
```

## What can the prototype software tool do?
As indicated, this is only a prototype software tool and should not be used in production projects. It allows packages to be initialised from EASUL plans and stored as ZIP files which can be shared and loaded elsewhere.

The code below shows how to use an existing package for pneumonia severity, based on the CURB-65 score (the exemplar package extends this with a machine learning model for risk of mortality). 

> [!NOTE]
> Visualisation images and outputs are only indicative. Please execute example Jupyter notebooks to see actual visualisations and outputs.

### Initialise a package, add steps to the workflow (plan) and store the package

```python
import ipso
from easul.step import EndStep, AlgorithmStep, BinaryDecision
from easul.source import ConstantSource
from ipso.example import curb65_score_algorithm
import easul as E
import operator

p = ipso.new("cap", description="Predicts in-hospital mortality for CAP patients")

# setup EASUL plan with CURB65 scoring algorithm
p.plan.add_step("high", EndStep(title="High severity"))
p.plan.add_step("moderate", EndStep(title="Moderate severity"))
p.plan.add_step("low", EndStep(title="Low severity"))

p.plan.add_step("curb65", AlgorithmStep(
    title="CURB65 severity",
    algorithm=curb65_score_algorithm(),
    source=ConstantSource(title="CURB65 observations", data={}),
    visual=E.Visual(title="CURB65 factor", elements=[
        E.ScoreValue(name="score", title="", round_dp=0),
        E.FactorBars(name="factors", title="Factors contributing to CURB65",
                   single_block_width=150, height=150),
        E.FactorTable(name="factor_tab", title="Breakdown and reason for CURB65 scoring"),
    ]),
    decision=E.SelectCaseDecision(cases=[
        E.DecisionCase(title="CURB65 0-1", true_step=p.plan.get_step("low"),
                     expression=E.BetweenExpression(input_field="value", from_value=0, to_value=1)),
        E.DecisionCase(title="CURB65 2", true_step=p.plan.get_step("moderate"),
                     expression=E.OperatorExpression(input_field="value", operator=operator.eq, value=2)),
        E.DecisionCase(title="CURB65 3-5", true_step=p.plan.get_step("severe"),
                     expression=E.BetweenExpression(input_field="value", from_value=3, to_value=5)),
    ]),
))
p.plan.add_step("admission", E.StartStep(title="Admission",
                                     next_step=p.plan.get_step("curb65")))

p.name              # "cap"
p.lifecycle_stage   # "design"
p.crate             # underlying rocrate.ROCrate

p.save("cap.zip")   # write package as RO-Crate-based ZIP
```

### Reload the package and use it

```python
q = ipso.load("cap.zip")   # reload the package
q.name                     # "cap"

# Execute the package contents by simulating data inputs.

# Using 'simulate' returns the outcome for the entire plan, or a single step
outcome = q.simulate({"curb65":{"confusion": 0, "urea": 25, "rr": 31, "sbp": 90, "dbp": 62, "age": 65}}, as_data=True)
outcome
```
```python
{'outcome_step': 'curb65',
 'next_step': 'severe',
 'reason': 'value between 3 and 5',
 'result': {'matched_factors': [{'title': 'High urea',
    'penalty': 1,
    'expression': 'urea > 19',
    'empty': False},
   {'title': 'High respiratory rate',
    'penalty': 1,
    'expression': 'rr >= 30',
    'empty': False},
   {'title': 'Age >= 65',
    'penalty': 1,
    'expression': 'age >= 65',
    'empty': False}],
  'value': 3,
  'label': None,
  'ranges': [],
  'data': {'confusion': False,
   'urea': 25.0,
   'rr': 31.0,
   'sbp': 90.0,
   'dbp': 62.0,
   'age': 65.0}}}
```

```python
# Render the plan (flowchart), or a single step's visuals (use_external uses CDN for MermaidJS)
q.visualise(use_external=True)
```
![img.png](assets/flowchart.png)

```python
q.visualise(step="curb65", data={"curb65": {"confusion": 0, "urea": 25, "rr": 31, "sbp": 90, "dbp": 62, "age": 65}})
```
![CURB65](assets/curb65.png)

## Notebook examples
Two example notebooks are included in ``examples``, based on two AI-CDS packages. 

The first notebook (``diabetes.ipynb``) demonstrates how to create a package containing a trained logistic regression model (using example diabetes data from the EASUL package). It then shows the  persistence, reloading of this package and a demonstration of its use. 

The second notebook (``cap.ipynb``) is based on community-acquired pneumonia and uses a pre-created package based on a local model and sensitive data. It shows how this can be reloaded and used. Due to ethical constraints around the sharing of data, the *cap* package can only be reconstructed on the HPC which was used to create it (see below for details of [validation scripts](#how-can-you-validate-the-exemplar)).

Both notebooks demonstrate how the packaging approach could help, not only with portability and sharing of AI-CDS but also the collection, integration and update of information in a single computational record during the developmental lifecycle.

## How can you validate the exemplar?

Scripts are provided (in the `scripts` directory) which can be used to validate the CAP exemplar package in different environments. Evidence from other environments, as well as the 'raw' predictions, measures and explanations are present in the `scripts/evidence` directory.

The most relevant scripts will be `04_generate_package_evidence` and `05_compare_evidence`.

Running `04_generate_package_evidence` will generate evidence for the current Python environment (using the synthetically generated data in `data/synthetic.csv`). This will include the model predictions, explanations and performance metrics. To then compare this generated evidence against the existing evidence and the raw values in the `data` directory the `05_compare_evidence.py` script can be used.

## Can the example packages be rebuilt?
As we do not have ethical approval to share the CAP data set used to train the model and calculate metrics and explainers in the CAP package, it is only possible to run `01_build_example_packages.py` and `03_generate_raw_evidence` on our local HPC system.

# How does serialisation work?
The serialisation approach uses a tiered rule-based approach, which navigates nested data structures. For simple data structures which do not involve any code (e.g. EASUL entities, dictionaries and lists), data is converted into and out of a JSON format with use of simple types (e.g. int, float, boolean). More complex components are handled according to an appropriate rule, unless they are unrecognised.