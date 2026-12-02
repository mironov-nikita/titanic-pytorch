# titanic-pytorch

Predicting who survived the Titanic with a simple neural network in PyTorch. One of my first ML projects.

## Data

`train_and_test2.csv` - Titanic passengers (1309 rows) already turned into numbers.
Features used: class, sex, age, siblings/spouses, parents/children, fare, port of embarkation.
Missing age and fare are filled with the median.

First 80% of rows - train, last 20% - test.

## Model

MLP 7 -> 32 -> 64 -> 32 -> 1 with sigmoid at the end, BCELoss, Adam.

The best accuracy I got on the test part was about 89%.

## Usage

```
pip install torch pandas
python main.py
```

`1` - train 10 epochs, `2` - test loss, `3` - accuracy. Weights are saved to `checkpoints/`.
