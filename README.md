# DS2500

Before modeling, we still need to finish preparing the German Credit data: make the 70/30 stratified train/test split, one-hot encode unordered categoricals, code ordered ones ordinally, and scale the numeric columns for logistic regression. We'll also move the HMEQ imputation and capping inside the training split so no test information leaks in. For Taiwan, we'll recode the default column to 1 = bad and narrow the data to the columns shared with German Credit (payment history, debt, age).

The big remaining task after that is modeling. By Nov 22, Justin finishes the logistic regression on German Credit and Alina builds the decision tree and random forest on the same split. Nicholas and Lucy finish the remaining Taiwan and HMEQ work. By Nov 29 we ran both models on Taiwan and HMEQ using only features shared with German Credit. By Dec 4 we put the feature rankings side by side, write up the results, and decide how much of HMEQ to keep.

We're on track for German Credit and plan to start modeling Taiwan or HMEQ. HMEQ shares only a few traits with German Credit (job, loan amount, delinquency, debt ratio) and has a lot of missing data. If too few shared features remain, we'll cut it to descriptive analysis, as our proposal allowed, and explain why.

Since only 20 to 30% of applicants are bad risks, accuracy alone would be misleading. We'll focus on bad-risk recall and ROC-AUC, with precision, F1, and confusion matrices as backup, and compare training vs. test results to check for overfitting. Because German Credit's test set has only about 90 bad cases, we'll also use 5-fold cross-validation.



Find variables that are included in (HMEQ, German), (HMEQ, Taiwan), (German, Taiwan), and (German, HMEQ, Taiwan). 4 separate data sets that combines each respectively. Either binomial, (variable vs default risk and find probability). Or ML for each model (model a,b,c,and d). How do we answer question for ML? 
