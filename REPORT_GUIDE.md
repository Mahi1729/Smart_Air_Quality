# SmartAir — report writing guide (write in your own words)

## Chapter 1: Introduction
- Air pollution monitoring motivation
- Problem statement: estimating CO(GT) from historical environmental/sensor features
- Scope and limitations
- Why supervised regression is appropriate

## Chapter 2: Literature Survey
Find and read papers on:
- ML-based air-quality forecasting/regression
- Air Quality UCI dataset and sensor preprocessing
- Regression model comparison / interpretability
For each paper, record author/year, problem, dataset, method, result, and limitation. Cite papers you actually read.

## Chapter 3: Objectives and Research Gaps
Possible testable project-specific gaps:
1. How does using a selected set of environmental/sensor features affect prediction error?
2. Which baseline model provides the best error-versus-complexity trade-off?
3. Does tuning improve the Random Forest baseline under chronological validation?
Objectives should map directly to experiments you perform.

## Chapter 4: Methodology
- Dataset source, rows/columns, target and inputs
- Missing-value marker (-200), cleaning, feature selection
- Chronological split (80% train / 20% test)
- Algorithms and their assumptions
- Search space, TimeSeriesSplit, selected hyperparameters
- Model explanation and limitations

## Chapter 5: Results and Discussion
- Insert your actual model_comparison.csv results
- Compare MAE, RMSE and R²; explain why metrics differ
- Discuss test-period errors and limitations
- App screenshots and demo steps
- Conclusion and future work
- References

**Important:** Never invent research citations or model scores. Report the values produced by your own run.
