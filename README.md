# Ensemble Learning (Voting) - Multi-class Classification

Predicting the **price range of a mobile phone** (4 classes) by combining **3 different models**
(Logistic Regression, SVM, Random Forest) with **Voting**.

## Dataset
[Mobile Price Classification](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification) from Kaggle (`train.csv`).

| Property | Value |
|---|---|
| Samples | 2000 phones |
| Features | 20 (battery_power, ram, px_height, px_width, int_memory, ...) |
| Target | `price_range`: 0 = low, 1 = medium, 2 = high, 3 = very high |
| Classes | 500 phones in each class (balanced) |

## Repository structure
```
├── data/
│   └── train.csv
├── notebooks/
│   └── ensemble_voting.ipynb
├── images/
│   ├── models_vs_voting.png
│   └── confusion_matrix.png
├── requirements.txt
└── README.md
```

## Method
1. **Split:** 60% train (1200), 20% validation (400), 20% test (400)
2. **Preprocessing:** standardization (fit on train only)
3. **Three base models**
   - **Logistic Regression:** linear model with a probability for every class
   - **SVM (linear kernel):** boundary with the biggest margin (the linear kernel was the best one in assignment 4)
   - **Random Forest:** 100 decision trees that vote
4. **Voting**
   - **Hard voting:** every model gives its class, the class with the most votes wins
   - **Soft voting:** the average of the 3 models' probabilities, the class with the highest average wins
   - Hard and soft voting were compared on the **validation** set, and **soft voting** was chosen
5. **Metrics (test set):** Accuracy, macro Precision, Recall and F1, confusion matrix

## Results

| Model | Validation Acc. | Test Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.943 | 0.970 | 0.970 | 0.971 | 0.970 |
| SVM (linear) | 0.948 | 0.955 | 0.955 | 0.956 | 0.955 |
| Random Forest | 0.868 | 0.868 | 0.870 | 0.871 | 0.869 |
| Hard Voting | 0.938 | 0.968 | 0.968 | 0.969 | 0.968 |
| **Soft Voting (chosen)** | **0.948** | **0.965** | **0.965** | **0.966** | **0.965** |

![Single models vs voting](images/models_vs_voting.png)

![Confusion matrix of soft voting](images/confusion_matrix.png)

## Discussion
- **Soft voting** had the best validation accuracy (tied with the SVM), so it was chosen as the final model.
- On the test set, voting is better than the SVM and much better than the Random Forest, and almost the same as Logistic Regression.
- Logistic Regression alone is already very strong because the data is almost linear (RAM decides most of the price range), so there is little room for the ensemble to improve it.
  The Random Forest is weaker and makes different mistakes, so sometimes it pulls the vote to the wrong class.
- The advantage of voting is that it is **more stable**: it does not depend on a single model, and when one model is wrong the other two can correct it.
  Voting helps the most when the models have similar accuracy and make different mistakes.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
