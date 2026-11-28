# Zeolite Adsorption ML Analysis
 
Reproducible machine learning analysis predicting zeolite adsorption uptake
from synthesis parameters, accompanying the manuscript *"Machine
Learning-Assisted Prediction of Zeolite Crystal Properties and Adsorption
Behavior from Synthesis Parameters."*
 
## Data
 
This analysis uses the dataset published alongside:
 
> Li, X., Han, H., Evangelou, N., et al. (2023). Machine learning-assisted
> crystal engineering of a zeolite. *Nature Communications*, 14, 3152.
> https://doi.org/10.1038/s41467-023-38738-5
 
Data hosted at the PARADIM Data Collective:
https://doi.org/10.4863/zgzj-r136 — download `Combined_Machine_Learning-Results.xlsx`
from there and place it in this folder before running the script.
 
## Running the analysis
 
```bash
pip install pandas numpy scikit-learn xgboost matplotlib openpyxl
python3 zeolite_analysis_reproducible.py Combined_Machine_Learning-Results.xlsx
```
 
This reproduces Table 1 of the manuscript (`table1_reproduced.csv`) and
three reviewer-requested diagnostics: a learning curve, a feature
correlation/multicollinearity check, and partial dependence plots.
 
## Software versions
 
The exact package versions used for the result reported in the manuscript
are recorded in `versions_2026-11-28T16-50-53.txt`, captured automatically
by the script at run time — not transcribed from memory. Re-running this
script today will record a fresh versions file reflecting whatever package
versions are installed at that time; package versions are not guaranteed
to match across different runs or dates.
 
## License
 
The code in this repository is released under the MIT License (see
`LICENSE`). The dataset itself is not included here and remains subject to
PARADIM's own terms — see the DOI above.
 
