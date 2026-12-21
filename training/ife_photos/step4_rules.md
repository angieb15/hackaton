# Step 4 (IFE_train photos) - selection rules, fixed before any result

Model: logistic regression. All choices on TRAIN only (cross-validation). 10 classes: Negative + 8 single types + "More than one clone".

1. Settings (C, class_weight): highest mean **macro-recall** over the 10 classes.
2. Tie-break: gap smaller than the SD across folds -> the **simpler** setting (smaller C; no balancing before balancing).
3. Without Inconclusive: "healthy" threshold with the **fewest missed sick samples**, false alarms **<= 2% of healthy**.
4. With Inconclusive: three answers (healthy / type X / Inconclusive). **Inconclusive <= 5%** of samples; then fewest missed,
   false alarms <= 2%, then most correct answers.
5. The separate TEST set (sent later) used once at step 9; nothing changed afterwards.
6. Reported whatever they show: sensitivity, specificity, PPV/precision, NPV, per-class precision/recall/F1, accuracy,
   balanced accuracy, macro-F1, confusion matrix, coverage, accuracy on answered, train-vs-test gap.
