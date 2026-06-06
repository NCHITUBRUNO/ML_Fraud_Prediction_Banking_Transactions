The problem with predicting on all 10000 rows
The training rows (roughly 7500 rows) have already been seen by the models during training. 
When you predict on them, the models will perform artificially well because they essentially "memorized" those rows. 
This is called data leakage and means:

1) Accuracy looks higher than it really is
2) Fraud probabilities on training rows are overconfident
3) The results don't reflect how the model would perform on truly new, unseen transactions

What the test set (2500 rows) actually represents
The 2500 test rows are the only rows the models never saw during training, 
so predictions on them are honest and realistic. That's why model evaluation metrics (AUC, F1, accuracy) 
should always be reported on the test set only.

So what should you do?
It depends on your goal:

Goal						Use

Evaluating model performance honestly           Test set only (2500 rows)
Showing predictions for Power BI dashboard      All 10000 rows is fine
Submitting model metrics in your report         Test set only
Demonstrating what the model flags as fraud     All 10000 rows is fine

Bottom line — for your assignment and Power BI visualizations, using all 199 rows in the Predictions sheet is perfectly acceptable, as long as you clearly state in your report that evaluation metrics (AUC, confusion matrix, F1) are computed on the held-out test set only, and predictions on training rows may be optimistic. That distinction shows the examiner you understand the difference.