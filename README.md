# Wine Classifier

A small neural network (MLP) that looks at the chemistry of a wine and predicts which of 3 farms (vineyards) made it.

Built with scikit-learn on the classic [Wine dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset): 178 wines, 13 chemical measurements, 3 classes.

## Results

| Metric | Score |
| --- | --- |
| Training accuracy | 100.0% |
| Test accuracy (36 unseen wines) | 100.0% |

| Training loss | Confusion matrix |
| --- | --- |
| ![Loss curve](wine_loss_curve.png) | ![Confusion matrix](wine_confusion_matrix.png) |

![Alcohol vs color intensity by farm](wine_scatter.png)

## How it works

1. **Load** the Wine dataset (`X` = 178 x 13 measurements, `y` = farm 0, 1 or 2)
2. **Split** 80% training / 20% test
3. **Scale** each column with `StandardScaler` (fit on training data only)
4. **Train** an `MLPClassifier` with one hidden layer of 16 neurons
5. **Evaluate** accuracy on the test set
6. **Visualize** the loss curve, a scatter plot and a confusion matrix

## Run it

```bash
pip install -r requirements.txt
python3 wine_classifier.py
```

The script prints the results and saves the three PNG charts in the same folder.

## Study guide

[`Wine_Classifier_Study_Guide.pdf`](Wine_Classifier_Study_Guide.pdf) explains the code step by step, how the network learns, how to read the charts, common pitfalls, and includes a quiz and experiments to try.
